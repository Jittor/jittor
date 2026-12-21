#!/usr/bin/env python3
"""Validate bilingual Sphinx output and the curated API inventory."""

from __future__ import print_function

import argparse
import csv
from collections import Counter
import html
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import zlib


def _check_api(html_root, inventory_path):
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    issues = []
    checked = 0
    for page in inventory["pages"]:
        for docname in (page["docname"], page["docname"] + ".en"):
            html_path = html_root / (docname + ".html")
            if not html_path.is_file():
                issues.append("missing API page: {}".format(html_path))
                continue
            source = html_path.read_text(encoding="utf-8")
            identifier_list = re.findall(r'\bid=["\']([^"\']+)["\']', source)
            duplicates = sorted(
                identifier for identifier, count in Counter(identifier_list).items() if count > 1
            )
            if duplicates:
                issues.append(
                    "{} has duplicate HTML anchors: {}".format(docname, ", ".join(duplicates))
                )
            identifiers = set(identifier_list)
            for name in page["objects"]:
                checked += 1
                if name not in identifiers:
                    issues.append("{} has no HTML anchor in {}".format(name, docname))
    return issues, checked


def _missing_api_guidance(rendered):
    """Find public entries that have only a summary and a source link."""
    parts = re.split(r'\bid="((?:torch|jittor)\.[^"]+)"', rendered)
    for name, body in zip(parts[1::2], parts[2::2]):
        samples = re.findall(r'<details class="api-(?:details|example)" data-api="([^"]+)">', body)
        if name in samples:
            continue
        sources = re.search(r'<p class="api-sources">(.*?)</p>', body, re.S)
        if not sources or 'href="reference/' not in sources.group(1):
            yield name


def _check_navigation(html_root, docs_root):
    """Every source has a same-language sidebar and a link to its translation."""
    issues = []
    count = 0
    # The Sphinx v2 inventory has four header lines and a zlib-compressed body.
    inventory = (html_root / 'objects.inv').read_bytes().split(b'\n', 4)[-1]
    indexed = {}
    for line in zlib.decompress(inventory).decode('utf-8').splitlines():
        if line.startswith(('jittor.', 'torch.')):
            name, _, _, location, _ = line.split(maxsplit=4)
            indexed[name] = location.replace('$', name)
    search_en = (html_root / 'search.en.html').read_text(encoding='utf-8')
    if search_en.count('src="searchindex.en.js"') != 1 or 'href="search.html" rel="alternate"' not in search_en:
        issues.append('English search needs one localized index and a link to Chinese search')
    from sphinx.search import js_index
    english_index = js_index.loads((html_root / 'searchindex.en.js').read_text(encoding='utf-8'))
    english_targets = {
        prefix + '.' + obj[4]: english_index['docnames'][obj[0]]
        for prefix, entries in english_index['objects'].items() for obj in entries
    }
    for page in docs_root.rglob('*.md'):
        relative = page.relative_to(docs_root)
        if any(part.startswith(('_', '.')) for part in relative.parts):
            continue
        destination = html_root / relative.with_suffix('.html')
        if not destination.is_file():
            issues.append('missing rendered page: {}'.format(relative))
            continue
        source = destination.read_text(encoding='utf-8')
        english = page.name.endswith('.en.md')
        other = page.name[:-6] + '.html' if english else page.stem + '.en.html'
        if 'href="{}" rel="alternate"'.format(other) not in source:
            issues.append('missing translation link in {}'.format(relative))
        if source.count('search-button-field') != 1:
            issues.append('expected one search button in {}'.format(relative))
        if english:
            if 'search.en.html"' not in source or 'searchindex.en.js"' not in source:
                issues.append('English search missing in {}'.format(relative))
            if not re.search(r'class="(?:left-prev|right-next)"\s+href="[^"]+\.en\.html"', source):
                issues.append('missing English previous/next navigation in {}'.format(relative))
        sidebar = re.search(r'<nav class="bd-links\b.*?</nav>', source, re.S)
        links = re.findall(r'href="([^"#]+\.html)"', sidebar.group() if sidebar else '')
        if not links or any(link.endswith('.en.html') != english for link in links):
            issues.append('missing or mixed-language navigation in {}'.format(relative))
        if relative.parts[0] != 'api' or english:
            continue
        translated = destination.with_name(other)
        if not translated.exists():
            continue
        pattern = r'\bid="((?:torch|jittor)\.[^"]+)"'
        original = Counter(re.findall(pattern, source))
        localized = Counter(re.findall(pattern, translated.read_text(encoding='utf-8')))
        details = []
        for rendered, suffix in ((source, '.html'), (translated.read_text(encoding='utf-8'), '.en.html')):
            for name in _missing_api_guidance(rendered):
                issues.append('missing details, example or reference for {} in {}'.format(
                    name, relative.with_suffix(suffix)))
            sources = re.findall(r'<p class="api-sources">(.*?)</p>', rendered, re.S)
            if len(sources) != len(original) or any(
                'github.com/Jittor/jittor/blob/' not in row for row in sources
            ):
                issues.append('missing API source links in {}'.format(relative))
            links = [link for row in sources for link in re.findall(r'href="(reference/[^"]+)"', row)]
            for link in links:
                if link.endswith('.en.html') != (suffix == '.en.html') or not (destination.parent / link).is_file():
                    issues.append('missing or mixed-language reference {} in {}'.format(link, relative))
            details.append(Counter(link[:-len(suffix)] for link in links))
        if details[0] != details[1]:
            issues.append('different reference targets across languages in {}'.format(relative))
        if original != localized or any(n != 1 for n in original.values()):
            issues.append('mismatched or duplicate API anchors in {}'.format(relative))
        for name in original:
            if english_targets.get(name) != relative.with_suffix('.en').as_posix():
                issues.append('incorrect English search target for {}'.format(name))
            if indexed.get(name) != relative.with_suffix('.html').as_posix() + '#' + name:
                issues.append('missing or incorrect search target for {}'.format(name))
        count += len(original)
    return issues, count


def _check_api_details(html_root, api_root):
    """Ensure both languages expose every documented field under the right API."""
    expected = {}
    with (api_root / 'details.tsv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            for name in row['names'].split():
                expected.setdefault(name, []).append((row['zh'], row['en']))

    def normalize(value):
        # Sphinx converts quotes and dashes in prose with smart punctuation.
        return ''.join(value.translate(str.maketrans({
            '’': "'", '‘': "'", '“': '"', '”': '"', '–': '--', '…': '...',
        })).split())

    issues = []
    seen = [set(), set()]
    pattern = r'<details class="api-details" data-api="([^"]+)">(.*?)</details>'
    for page in (html_root / 'api').glob('*.html'):
        lang = int(page.name.endswith('.en.html'))
        rendered = page.read_text(encoding='utf-8')
        for name, body in re.findall(pattern, rendered, re.S):
            if name in seen[lang] or 'id="{}"'.format(name) not in rendered:
                issues.append('duplicate or misplaced detail for {} in {}'.format(name, page.name))
            seen[lang].add(name)
            text = normalize(html.unescape(re.sub(r'<[^>]+>', '', body)))
            if any(normalize(pair[lang]) not in text for pair in expected.get(name, [])):
                issues.append('missing reference text for {} in {}'.format(name, page.name))
    for name in sorted(expected.keys() - (seen[0] & seen[1])):
        issues.append('missing bilingual details for ' + name)
    if seen[0] != seen[1]:
        issues.append('different API detail aliases across languages')
    return issues


def _check_operator_examples(html_root, api_root):
    """Require one runnable example for each documented operator spelling."""
    issues = []
    with (api_root / "elementwise.tsv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    modules = {"core": "jittor", "var": "jittor.Var", "ops": "jittor.ops",
               "torch": "torch", "torch-tensor": "torch.Tensor"}
    for page, module in modules.items():
        column = "torch_names" if module.startswith("torch") else "names"
        expected = Counter(module + "." + name for row in rows for name in row[column].split())
        for suffix in (".html", ".en.html"):
            path = html_root / "api" / (page + suffix)
            if not path.is_file():
                issues.append("missing operator page: {}".format(path))
                continue
            source = path.read_text(encoding="utf-8")
            samples = re.findall(r'<details class="api-example" data-api="([^"]+)">(.*?)</details>',
                                 source, re.S)
            actual = Counter(name for name, body in samples if "<pre>" in body)
            if actual != expected:
                issues.append("{} operator examples missing {}, unexpected {}".format(
                    path, list((expected - actual).elements()), list((actual - expected).elements())))
    return issues


def _check_functional_examples(html_root):
    """Compare the displayed code against the same source exercised by pytest."""
    path = Path(__file__).resolve().parents[2] / "docs" / "_functional_examples.py"
    examples = runpy.run_path(str(path))["EXAMPLES"]
    issues = []
    pages = {"jittor.nn": "nn", "jittor.nn.functional": "functional",
             "torch.nn.functional": "torch-functional"}
    pattern = r'<details class="api-example" data-api="([^"]+)">(.*?)</details>'
    for module, page in pages.items():
        expected = {key for key in examples if key.rsplit(".", 1)[0] == module}
        if not expected:
            issues.append("missing functional examples for " + module)
        for ending in (".html", ".en.html"):
            path = html_root / "api" / (page + ending)
            if not path.is_file():
                issues.append("missing functional page: {}".format(path))
                continue
            seen = Counter()
            for name, body in re.findall(pattern, path.read_text(encoding="utf-8"), re.S):
                if name not in expected:
                    continue
                seen[name] += 1
                block = re.search(r"<pre>(.*?)</pre>", body, re.S)
                code = html.unescape(re.sub(r"<[^>]+>", "", block[1])).rstrip() if block else ""
                if code != examples[name]["code"]:
                    issues.append("rendered example differs for {} in {}".format(name, path))
            if seen != Counter(expected):
                issues.append("missing or duplicate functional example in {}".format(path))
    return issues


def _check_tutorials(html_root, repo):
    """Drive the check from examples so a forgotten course is a build failure."""
    import jupytext
    import nbformat

    issues = []
    cuda_scripts = []
    downloads = html_root / "_downloads" / "tutorials"
    sources = sorted((repo / "examples/notebooks").glob("*.md"))
    topics = [p for p in sources if p.name != "README.md" and not p.name.endswith(".en.md")]
    if not topics:
        issues.append("No tutorial sources found")
    for source in topics:
        original = jupytext.read(source, fmt="md:myst")
        cells = [cell for cell in original.cells if cell.cell_type == "code"]
        cpu = [cell.source for cell in cells if "skip-execution" not in cell.metadata.get("tags", ())]
        cuda = [cell.source for cell in cells if "skip-execution" not in cell.metadata.get("tags", ())
                or set(cell.metadata.get("tags", ())) == {"cuda", "skip-execution"}]
        for slug in (source.stem, source.stem + ".en"):
            html = html_root / "tutorials" / (slug + ".html")
            if not html.is_file():
                issues.append("Missing tutorial: " + slug)
                continue
            page = html.read_text(encoding="utf-8")
            editions = [(slug, cpu)]
            if len(cuda) > len(cpu):
                editions.append((slug + ".cuda", cuda))
            for stem, expected in editions:
                notebook = downloads / (stem + ".ipynb")
                script = downloads / (stem + ".py")
                if not notebook.is_file() or not script.is_file():
                    issues.append("Missing tutorial download: " + stem)
                    continue
                for asset in (notebook, script):
                    if 'href="../_downloads/tutorials/{}"'.format(asset.name) not in page:
                        issues.append("Missing download link: " + asset.name)
                nb = nbformat.read(notebook, as_version=4)
                for cell in nb.cells:
                    if cell.cell_type == "markdown":
                        for name in re.findall(r"\]\(attachment:([^)]+)\)", cell.source):
                            if not cell.get("attachments", {}).get(name):
                                issues.append("Missing notebook attachment: {}:{}".format(stem, name))
                    elif "skip-execution" in cell.metadata.get("tags", ()):
                        issues.append("Unexpected skipped code cell in " + stem)
                published = [c.source for c in nb.cells if c.cell_type == "code"]
                if (not expected or expected != published
                        or "\n\n".join(expected) + "\n" != script.read_text(encoding="utf-8")):
                    issues.append("Tutorial code differs from the runnable source: " + stem)
                elif stem == source.stem + ".cuda":
                    cuda_scripts.append(script)
    return issues, len(topics), cuda_scripts


def _run_cuda_tutorials(scripts):
    """Run only downloads checked against the canonical cells, once per course."""
    if not scripts:
        raise SystemExit("No CUDA tutorial downloads found")
    for script in scripts:
        print("Running {}".format(script.name), flush=True)
        with tempfile.TemporaryDirectory(prefix="jittor-tutorial-") as directory:
            subprocess.run([sys.executable, str(script)], cwd=directory, check=True, timeout=900)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs" / "api" / "inventory.json",
    )
    parser.add_argument(
        "--run-cuda", action="store_true",
        help="After checking this build, run its CUDA tutorials using the installed packages.",
    )
    args = parser.parse_args(argv)
    issues = []
    html_root = args.html.resolve()
    index = html_root / "index.html"
    if not index.is_file() or index.stat().st_size == 0:
        issues.append("index.html is missing or empty")
    elif "Jittor 文档" not in index.read_text(encoding="utf-8"):
        issues.append("index.html does not carry the Chinese site title")
    logo = html_root / "_static" / "logo.png"
    if not logo.is_file() or logo.stat().st_size == 0:
        issues.append("rendered logo is missing or empty")
    api_issues, checked = _check_api(html_root, args.inventory.resolve())
    issues.extend(api_issues)
    navigation, entries = _check_navigation(html_root, args.inventory.resolve().parents[1])
    issues.extend(navigation)
    issues.extend(_check_api_details(html_root, args.inventory.resolve().parent))
    issues.extend(_check_operator_examples(html_root, args.inventory.resolve().parent))
    issues.extend(_check_functional_examples(html_root))
    tutorials, courses, cuda_scripts = _check_tutorials(html_root, args.inventory.resolve().parents[2])
    issues.extend(tutorials)

    if issues:
        print("\n".join("ERROR: " + issue for issue in issues), file=sys.stderr)
        return 1
    if args.run_cuda:
        _run_cuda_tutorials(cuda_scripts)
    print("documentation build OK: {} API objects, {} paired entries, {} bilingual tutorials".format(
        checked, entries, courses))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
