#!/usr/bin/env python3
"""Validate bilingual Sphinx output and the curated API inventory."""

from __future__ import print_function

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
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
        if original != localized or any(n != 1 for n in original.values()):
            issues.append('mismatched or duplicate API anchors in {}'.format(relative))
        for name in original:
            if english_targets.get(name) != relative.with_suffix('.en').as_posix():
                issues.append('incorrect English search target for {}'.format(name))
            if indexed.get(name) != relative.with_suffix('.html').as_posix() + '#' + name:
                issues.append('missing or incorrect search target for {}'.format(name))
        count += len(original)
    return issues, count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs" / "api" / "inventory.json",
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

    if issues:
        print("\n".join("ERROR: " + issue for issue in issues), file=sys.stderr)
        return 1
    print("documentation build OK: {} API objects, {} paired entries".format(checked, entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
