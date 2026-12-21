"""Contracts for the canonical Sphinx/MyST documentation toolchain."""

from __future__ import print_function

import ast
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from _helpers.child_process import run_python_child


EXPECTED_EXTENSIONS = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosectionlabel",
]


def _assignment(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return node.value
    raise AssertionError("missing assignment: {}".format(name))


class TestDocsStructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.docs_root = cls.repo_root / "docs"
        if not (cls.repo_root / "pyproject.toml").is_file():
            raise unittest.SkipTest("documentation contracts require a source checkout")

    def test_one_canonical_documentation_tree_remains(self):
        self.assertTrue((self.docs_root / "conf.py").is_file())
        self.assertTrue((self.docs_root / "index.md").is_file())
        self.assertTrue((self.repo_root / "AGENTS.md").is_file())
        retired = (
            "doc",
            "docs/results",
            "docs/slides",
            "agent",
            "agent/design",
            "agent/results",
            "agent/baselines",
            "agent/scripts",
            "agent/manuals",
            "agent/skills/jittor-dev-context",
            "agent/skills/github-collaboration-commit",
            "asv.conf.json",
            "bench",
            "benchmarks",
            "benchmarks/asv.conf.json",
            "AWESOME-JITTOR-LIST.md",
            "AWESOME-JITTOR-LIST.cn.md",
            "README.src.md",
            "python/jittor_utils/translator.py",
            "tools/docs/legacy/make_doc.py",
        )
        for relative in retired:
            with self.subTest(path=relative):
                self.assertFalse((self.repo_root / relative).exists())
        tracked = subprocess.run(
            ("git", "ls-files", "--", "*.src.md"),
            cwd=str(self.repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=True,
        )
        self.assertEqual(tracked.stdout, "")
        self.assertFalse(list(self.repo_root.rglob("*.src.md")))
        self.assertFalse(list(self.repo_root.rglob("*.ipynb")))

    def test_sphinx_configuration_is_myst_only_and_import_safe(self):
        path = self.docs_root / "conf.py"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path), feature_version=(3, 7))
        self.assertEqual(ast.literal_eval(_assignment(tree, "extensions")), EXPECTED_EXTENSIONS)
        self.assertEqual(ast.literal_eval(_assignment(tree, "source_suffix")), {".md": "markdown"})
        self.assertEqual(ast.literal_eval(_assignment(tree, "html_theme")), "sphinx_book_theme")
        sidebars = ast.literal_eval(_assignment(tree, "html_sidebars"))
        self.assertIn("version-switcher.html", sidebars["**"])
        self.assertIn("language-switcher.html", sidebars["**"])
        theme_options = _assignment(tree, "html_theme_options")
        self.assertIsInstance(theme_options, ast.Dict)
        option_keys = {
            ast.literal_eval(key): value
            for key, value in zip(theme_options.keys, theme_options.values)
            if isinstance(key, ast.Constant)
        }
        self.assertEqual(ast.literal_eval(option_keys["navbar_persistent"]), [])
        self.assertIs(ast.literal_eval(_assignment(tree, "autosummary_generate")), False)
        self.assertIs(ast.literal_eval(_assignment(tree, "nitpicky")), True)
        intersphinx = ast.literal_eval(_assignment(tree, "intersphinx_mapping"))
        self.assertEqual(set(intersphinx), {"python", "numpy", "pytorch"})

        release = _assignment(tree, "release")
        self.assertIsInstance(release, ast.Call)
        self.assertIsInstance(release.func, ast.Name)
        self.assertEqual(release.func.id, "version")
        self.assertEqual(ast.literal_eval(release.args[0]), "jittor")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names]
                self.assertNotIn("jittor", names)
            if isinstance(node, ast.Attribute) and node.attr == "path":
                self.assertFalse(isinstance(node.value, ast.Name) and node.value.id == "sys")
        for forbidden in (
            "recommonmark",
            "AutoStructify",
            "sphinx_rtd_theme",
            "../../python",
            "Var.__module__",
        ):
            self.assertNotIn(forbidden, source)
        self.assertIn("from importlib_metadata import version", source)
        adapter = (self.docs_root / "_myst_autodoc.py").read_text(encoding="utf-8")
        ast.parse(adapter, filename="docs/_myst_autodoc.py", feature_version=(3, 7))
        self.assertIn("MockRSTParser", adapter)
        self.assertIn("descriptions.tsv", adapter)
        self.assertIn('"inventory.json"', adapter)
        self.assertNotIn("eval-rst", adapter)

    def test_site_navigation_is_hidden_on_github_and_expanded_for_sphinx(self):
        import re

        tree = ast.parse((self.docs_root / "conf.py").read_text())
        handler = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef) and node.name == "_expand_sphinx_only")
        namespace = {"re": re}
        exec(compile(ast.Module(body=[handler], type_ignores=[]), "conf.py", "exec"), namespace)
        for fence in ("```", ":::"):
            directive = fence + "{toctree}\n:hidden:\n\nchild\n" + fence
            source = ["# Title\n<!-- ordinary comment -->\n<!-- sphinx-only\n" + directive + "\n-->\n"]
            namespace["_expand_sphinx_only"](None, "index", source)
            self.assertEqual(source[0], "# Title\n<!-- ordinary comment -->\n" + directive + "\n")
        for page in self.docs_root.rglob("*.md"):
            text = page.read_text(encoding="utf-8")
            visible = re.sub(r"<!--.*?-->", "", text, flags=re.S)
            self.assertNotIn("{toctree}", visible, str(page))

    def test_content_manifest_accounts_for_every_legacy_page(self):
        manifest = json.loads(
            (self.docs_root / "content-manifest.json").read_text(encoding="utf-8")
        )
        entries = manifest["entries"]
        legacy = [entry["legacy"] for entry in entries]
        self.assertEqual(len(legacy), len(set(legacy)))
        self.assertTrue(legacy)
        for entry in entries:
            with self.subTest(legacy=entry["legacy"]):
                self.assertEqual(entry["status"], "verified")
                self.assertFalse((self.repo_root / entry["legacy"]).exists())
                docname = entry["docname"]
                if docname is not None:
                    target = self.docs_root / docname
                    if target.suffix == "":
                        target = target.with_suffix(".md")
                    self.assertTrue(target.is_file(), str(target))
                for asset in entry["assets"]:
                    self.assertTrue((self.docs_root / asset).is_file(), asset)

    def test_api_pages_auto_discover_members_and_inventory_is_unique(self):
        inventory = json.loads(
            (self.docs_root / "api" / "inventory.json").read_text(encoding="utf-8")
        )
        objects = []
        docnames = []
        for page in inventory["pages"]:
            docnames.append(page["docname"])
            path = self.docs_root / (page["docname"] + ".md")
            source = path.read_text(encoding="utf-8")
            self.assertIn(":::{autopublicmodule}", source)
            self.assertNotIn(":members:", source)
            self.assertNotIn(":imported-members:", source)
            self.assertNotIn("eval_rst", source)
            self.assertNotIn("undoc-members", source)
            modules = {
                line.split(None, 1)[1]
                for line in source.splitlines()
                if line.startswith(":::{autopublicmodule} ")
            }
            for name in page["objects"]:
                objects.append(name)
                self.assertIn(name.rsplit(".", 1)[0], modules)
        self.assertEqual(len(docnames), len(set(docnames)))
        self.assertEqual(len(objects), len(set(objects)))
        index = (self.docs_root / "api" / "index.md").read_text(encoding="utf-8")
        self.assertIn(":::{autosummary}", index)

    def test_native_method_aliases_use_the_bound_descriptor_signature(self):
        path = self.docs_root / "_api_catalog.py"
        spec = spec_from_file_location("_jittor_docs_catalog", path)
        catalog = module_from_spec(spec)
        spec.loader.exec_module(catalog)
        # Built-in method descriptors exercise the same identity checks as
        # extension types, without installing the Torch compatibility layer.
        bindings = {
            (True, "append"): ("(self, value: Var)", 11),
            (True, "alias"): ("(self, x: Var, value: Var)", 22),
        }
        lookup = catalog._binding_for
        self.assertEqual(lookup("jittor.Var", "alias", list.append, list, bindings),
                         ("(self, value: Var)", 11))
        self.assertEqual(lookup("torch.Tensor", "alias", list.append, list, bindings),
                         ("(self, value: Tensor)", 11))
        for replacement in (dict.get, lambda self, value: value):
            self.assertEqual(lookup("torch.Tensor", "append", replacement, list, bindings),
                             ("", None))
        self.assertEqual(lookup("torch.Tensor", "append", list.append, list, {}), ("", None))
        self.assertEqual(lookup("torch.nn", "append", list.append, list, bindings), ("", None))

    def test_functional_examples_survive_html_rendering_in_both_languages(self):
        import html
        import runpy

        helper = self.repo_root / "tools/docs/check_build.py"
        check = runpy.run_path(str(helper))["_check_functional_examples"]
        examples = runpy.run_path(str(self.docs_root / "_functional_examples.py"))["EXAMPLES"]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "api").mkdir()
            for module, page in (("jittor.nn", "nn"), ("jittor.nn.functional", "functional"),
                                 ("torch.nn.functional", "torch-functional")):
                blocks = []
                for name, entry in examples.items():
                    if name.rsplit(".", 1)[0] == module:
                        code = html.escape(entry["code"])
                        blocks.append(f'<details class="api-example" data-api="{name}">'
                                      f'<pre><span>{code}</span></pre></details>')
                self.assertTrue(blocks)
                for ext in (".html", ".en.html"):
                    (root / "api" / (page + ext)).write_text("".join(blocks), encoding="utf-8")
            self.assertEqual(check(root), [])
            target = root / "api/torch-functional.en.html"
            original = target.read_text(encoding="utf-8")
            for changed in ("", original * 2, original.replace("result = ", "broken = ", 1)):
                target.write_text(changed, encoding="utf-8")
                self.assertTrue(check(root))

    def test_api_build_checker_rejects_duplicate_html_ids(self):
        checker_path = self.repo_root / "tools" / "docs" / "check_build.py"
        spec = spec_from_file_location("_jittor_docs_check_build", str(checker_path))
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        checker = module_from_spec(spec)
        spec.loader.exec_module(checker)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            html = root / "api" / "sample.html"
            html.parent.mkdir(parents=True)
            html.write_text(
                '<div id="jittor.sample"></div><div id="jittor.sample"></div>',
                encoding="utf-8",
            )
            inventory = root / "inventory.json"
            inventory.write_text(
                json.dumps({"pages": [{"docname": "api/sample", "objects": ["jittor.sample"]}]}),
                encoding="utf-8",
            )
            issues, checked = checker._check_api(root, inventory)
        self.assertEqual(checked, 1)
        self.assertTrue(any("duplicate HTML anchors" in issue for issue in issues))

    def test_api_build_checker_checks_both_languages(self):
        spec = spec_from_file_location("_docs_checker", str(
            self.repo_root / "tools/docs/check_build.py"))
        checker = module_from_spec(spec)
        spec.loader.exec_module(checker)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "api").mkdir()
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps({"pages": [{
                "docname": "api/sample", "objects": ["jittor.Sample"],
            }]}), encoding="utf-8")
            (root / "api/sample.html").write_text('<div id="jittor.Sample"></div>')
            issues, checked = checker._check_api(root, inventory)
            self.assertEqual(checked, 1)
            self.assertTrue(any("missing API page" in issue and "sample.en.html" in issue
                                for issue in issues))
            translated = root / "api/sample.en.html"
            translated.write_text('<div id="jittor.sample"></div>')
            issues, checked = checker._check_api(root, inventory)
            self.assertEqual(checked, 2)
            self.assertEqual(issues, ["jittor.Sample has no HTML anchor in api/sample.en"])
            translated.write_text('<div id="jittor.Sample"></div>')
            self.assertEqual(checker._check_api(root, inventory), ([], 2))
            translated.write_text('<div id="jittor.Sample"></div>' * 2)
            issues, checked = checker._check_api(root, inventory)
            self.assertTrue(any("api/sample.en has duplicate HTML anchors" in issue
                                for issue in issues))

    def test_translated_autodoc_keeps_local_targets_without_global_registration(self):
        from types import SimpleNamespace

        source = self.docs_root / "_myst_autodoc.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        bridge = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "PublicAutomoduleBridge")
        method = next(node for node in bridge.body
                      if isinstance(node, ast.FunctionDef) and node.name == "_source")
        targets = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef) and node.name == "_local_api_targets")
        namespace = {"_ALIAS_PREFIX": "jittor-rst-", "_public_members": lambda module: [
            ("Sample", None, "autoclass"), ("extra", None, "autofunction")],
            "addnodes": SimpleNamespace(desc_signature=object)}
        exec(compile(ast.Module(body=[method, targets], type_ignores=[]), str(source), "exec"),
             namespace)
        owner = SimpleNamespace(arguments=["jittor"], env=SimpleNamespace(docname="api/sample"),
                                _rich_objects=lambda module: {"jittor.Sample"})
        canonical = namespace["_source"](owner)
        self.assertNotIn(":no-index:", canonical)
        owner.env.docname += ".en"
        translated = namespace["_source"](owner)
        self.assertEqual(translated.count(":no-index:"), 2)
        self.assertIn("jittor-rst-autoclass:: jittor.Sample", translated)
        self.assertNotIn("jittor.extra", translated)
        namespace["_public_members"] = lambda module: [("Var", None, "autoclass")]
        owner._rich_objects = lambda module: {"jittor.Var"}
        owner.env.app = SimpleNamespace(api_signatures={"jittor": {"Var": ("(v, dtype=..., /)",)}})
        self.assertIn(".. py:class:: Var(v, dtype=..., /)", namespace["_source"](owner))
        signatures = [dict(module="jittor", fullname="Sample", ids=[]),
                      dict(module="jittor", fullname="Sample", ids=[]),
                      dict(module="jittor", fullname="Sample.method", ids=[])]
        document = SimpleNamespace(ids={})
        def note_target(node):
            for identifier in node["ids"]:
                self.assertNotIn(identifier, document.ids)
                document.ids[identifier] = node
        document.note_explicit_target = note_target
        root = SimpleNamespace(findall=lambda kind: signatures)
        namespace["_local_api_targets"]([root], document)
        self.assertEqual(set(document.ids), {"jittor.Sample", "jittor.Sample.method"})
        self.assertEqual(signatures[1]["ids"], [])

    def test_bilingual_autodoc_uses_the_canonical_inventory(self):
        # Execute the production method without importing Sphinx or Jittor.
        from types import SimpleNamespace

        source = self.docs_root / "_myst_autodoc.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        bridge = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "PublicAutomoduleBridge")
        method = next(node for node in bridge.body
                      if isinstance(node, ast.FunctionDef) and node.name == "_rich_objects")
        namespace = {"Path": Path, "json": json}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        rich_objects = namespace["_rich_objects"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inventory = root / "api" / "inventory.json"
            inventory.parent.mkdir()
            inventory.write_text(json.dumps({"pages": [{
                "docname": "api/contrib",
                "objects": ["jittor.contrib.concat", "jittor.contrib.stack", "jittor.nn.Linear"],
            }]}), encoding="utf-8")
            dependencies = []
            env = SimpleNamespace(srcdir=str(root), docname="api/contrib",
                                  note_dependency=dependencies.append)
            owner = SimpleNamespace(env=env)
            for docname in ("api/contrib", "api/contrib.en"):
                with self.subTest(docname=docname):
                    env.docname = docname
                    self.assertEqual(rich_objects(owner, "jittor.contrib"),
                                     {"jittor.contrib.concat", "jittor.contrib.stack"})
                    self.assertEqual(dependencies[-1], str(inventory))
            env.docname = "api/missing.en"
            with self.assertRaisesRegex(RuntimeError, "API inventory has no page for api/missing.en"):
                rich_objects(owner, "jittor.contrib")
            inventory.unlink()
            with self.assertRaises(FileNotFoundError):
                rich_objects(owner, "jittor.contrib")

    def test_governance_rejects_dated_reports_but_keeps_topic_documents(self):
        checker_path = self.repo_root / "tools" / "docs" / "check_governance.py"
        spec = spec_from_file_location("_jittor_docs_governance", str(checker_path))
        checker = module_from_spec(spec)
        spec.loader.exec_module(checker)
        with TemporaryDirectory() as directory:
            checker.REPO_ROOT = Path(directory)
            dated = (
                "docs/results/2026-11-02-validation.md",
                "docs/results/2026-11-02-validation.en.md",
                "docs/development/2026-11-02.md",
                "docs/notes/validation-2026-11-02.en.md",
            )
            retained = (
                "docs/development/core-validation.md",
                "docs/development/core-validation.en.md",
                "docs/project/releases/2.0.md",
                "docs/notes/iso-8601.md",
                "agent/skills/example/references/2026-11-02.md",
            )
            for relative in dated:
                with self.subTest(path=relative):
                    errors = checker.check_document_names([checker.REPO_ROOT / relative])
                    self.assertEqual(len(errors), 1)
                    self.assertIn(relative, errors[0])
                    self.assertIn("GitHub issues/PRs", errors[0])
            self.assertEqual(checker.check_document_names([
                checker.REPO_ROOT / relative for relative in retained
            ]), [])

    def test_api_contract_catches_default_and_keyword_only_changes(self):
        path = self.docs_root / "_myst_autodoc.py"
        definition = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                          if isinstance(node, ast.FunctionDef) and node.name == "_call_contract")
        namespace = {"ast": ast}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
        contract = namespace["_call_contract"]
        expected = contract("(self, x, *, eps: float = 1e-05) -> None")
        self.assertEqual(expected, contract("(x, *, eps=0.00001)"))
        self.assertNotEqual(expected, contract("(x, *, eps=1e-6)"))
        self.assertNotEqual(expected, contract("(x, eps=1e-5)"))
        self.assertNotEqual(expected, contract("(x, *, eps)"))

    def test_governance_ignores_indexed_calls_but_checks_adjacent_links(self):
        path = self.repo_root / "tools" / "docs" / "check_governance.py"
        spec = spec_from_file_location("_jittor_docs_governance", str(path))
        checker = module_from_spec(spec)
        spec.loader.exec_module(checker)
        line = "`schedules[i](epoch)` and ``calls[`name`](x)``; [`StepLR`](step-lr.md)"
        self.assertEqual(list(checker.link_targets(line)), ["step-lr.md"])

    def test_documentation_tree_has_no_dated_report_names(self):
        checker_path = self.repo_root / "tools" / "docs" / "check_governance.py"
        spec = spec_from_file_location("_jittor_docs_governance", str(checker_path))
        checker = module_from_spec(spec)
        spec.loader.exec_module(checker)
        self.assertEqual(checker.check_document_names(self.docs_root.rglob("*.md")), [])

    def test_docs_dependencies_are_locked_without_legacy_plugins(self):
        direct = {
            line.strip()
            for line in (self.repo_root / "requirements" / "docs.in")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and not line.startswith("#")
        }
        self.assertEqual(
            direct,
            {
                "sphinx",
                "myst-parser",
                "sphinx-book-theme",
                "sphinx-intl",
                "jupytext==1.17.3",
                "nbconvert",
                "ipykernel",
                'importlib-metadata; python_version < "3.8"',
            },
        )
        lock = (self.repo_root / "requirements" / "docs.txt").read_text(encoding="utf-8")
        lines = [line for line in lock.splitlines() if line and not line.startswith("#")]
        self.assertTrue(lines)
        self.assertTrue(all("==" in line for line in lines))
        lowered = lock.lower()
        self.assertIn('importlib-metadata==6.7.0; python_version < "3.8"', lowered)
        for forbidden in ("recommonmark", "sphinx-rtd-theme", "sphinx-autobuild"):
            self.assertNotIn(forbidden, lowered)

    def test_nox_and_ci_expose_all_documentation_gates(self):
        nox_source = (self.repo_root / "noxfile.py").read_text(encoding="utf-8")
        tree = ast.parse(nox_source, filename="noxfile.py", feature_version=(3, 7))
        functions = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.assertEqual({"docs", "docs_links", "tutorials"} - functions, set())
        for option in ('"-E"', '"-a"', '"-W"', '"--keep-going"', '"-n"'):
            self.assertIn(option, nox_source)
        self.assertIn("autodoc imported the source tree", nox_source)
        workflow = (self.repo_root / ".github" / "workflows" / "docs.yml").read_text(
            encoding="utf-8"
        )
        for session in ("docs", "docs_links", "tutorials"):
            self.assertIn(session, workflow)

    def _tracked(self, pattern):
        """Repository-tracked documentation paths matching ``pattern``."""
        completed = subprocess.run(
            ("git", "ls-files", "--", "docs/" + pattern),
            cwd=str(self.repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=True,
        )
        return [line for line in completed.stdout.splitlines() if line]

    def test_sources_and_catalogs_contain_no_generated_output(self):
        """No generated documentation output is committed.

        The check is against tracked content, not the working tree: building the
        translated documentation writes ``.mo`` catalogs next to their ``.po``
        sources, and ``.gitignore`` already declares them as output. Failing
        merely because someone built the docs would report a clean repository as
        broken.
        """
        for pattern in ("*.rst", "*.pot", "*.mo", "*.html"):
            tracked = self._tracked(pattern)
            # The hand-written Sphinx sidebar component is a source template.
            expected = ["docs/_templates/language-switcher.html"] if pattern == "*.html" else []
            self.assertEqual(tracked, expected, pattern)
        self.assertEqual(self._tracked("_build/**"), [])
        self.assertFalse(any(path.is_dir() for path in self.docs_root.glob("_build/*")))
        for path in self.docs_root.rglob("*.po"):
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("#, fuzzy", source)
            self.assertNotIn("#~ msgid", source)

    def test_active_docs_references_do_not_point_at_retired_pipeline(self):
        candidates = [
            self.repo_root / "README.md",
            self.repo_root / "noxfile.py",
            self.repo_root / "pyproject.toml",
        ]
        candidates.extend(self.docs_root.rglob("*.md"))
        candidates.extend((self.repo_root / ".github").rglob("*.yml"))
        forbidden = (
            "doc/source",
            "build_doc.sh",
            "README.src.md",
            "jittor_utils.translator",
            "tools/docs/legacy",
            "recommonmark",
            "AutoStructify",
        )
        violations = []
        for path in candidates:
            source = path.read_text(encoding="utf-8", errors="replace")
            for marker in forbidden:
                if marker in source:
                    violations.append("{}: {}".format(path.relative_to(self.repo_root), marker))
        self.assertEqual(violations, [])

    def test_readme_says_what_the_first_run_costs(self):
        """`pip install jittor` is not the whole story and the README has to say so.

        A first import builds the C++ core, needs the network once, and leaves
        1-2 GB of cache. None of that was written down, so every one of those
        arrived as a surprise -- and the surprise looks like a hang. The
        Chinese README is the default; the English one carries the same facts.
        """
        readme = (self.repo_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("首次运行", readme)
        self.assertIn("离线安装", readme)
        for marker in (
            "python -m jittor_utils.preflight",
            "python -m jittor_utils.clean_cache",
            "JITTOR_OFFLINE_PATH",
            "JITTOR_HOME",
            "nvcc_path",
            "cache_name",
        ):
            self.assertIn(marker, readme, marker)
        english = (self.repo_root / "README.en.md").read_text(encoding="utf-8")
        for marker in (
            "What the first run does",
            "Offline install",
            "python -m jittor_utils.preflight",
            "python -m jittor_utils.clean_cache",
            "JITTOR_OFFLINE_PATH",
            "JITTOR_HOME",
            "nvcc_path",
            "cache_name",
        ):
            self.assertIn(marker, english, marker)

    def test_readme_does_not_promise_an_automatic_cuda_download(self):
        """It did, for a while after the behaviour was removed.

        `[9.02]` deleted the import-time toolkit download; the README kept
        offering "its automatic JTCUDA fallback" as the way `nvcc` gets there.
        A promise nothing checks is a promise that outlives the code.
        """
        readme = (self.repo_root / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("automatic JTCUDA", readme)
        self.assertNotIn("自动 JTCUDA", readme)
        self.assertIn("不会自动下载", readme)
        english = (self.repo_root / "README.en.md").read_text(encoding="utf-8")
        self.assertNotIn("automatic JTCUDA", english)
        self.assertIn("does not download one", english)

    def test_internal_markdown_links_pass(self):
        result = run_python_child(
            ["tools/docs/check_links.py"], cwd=self.repo_root, merge_stderr=True
        )
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_every_page_is_reachable_and_every_toctree_entry_exists(self):
        """No orphan pages, no dangling toctree entries.

        Four contributor documents -- ``storage-layout``,
        ``jit-operator-source``, ``error-categories`` and
        ``async-error-diagnostics`` -- sat in ``docs/development`` with zero
        inbound links and no toctree entry. They built into pages nobody could
        navigate to, and Sphinx's "not included in any toctree" warning is not
        an error, so nothing failed. Both directions are checked because the
        opposite rot -- a toctree naming a page that was moved or deleted --
        breaks the build instead of hiding, but is cheaper to catch here.
        """
        import re

        docs = self.repo_root / "docs"
        referenced = set()
        for page in docs.rglob("*.md"):
            text = page.read_text(encoding="utf-8")
            blocks = re.findall(r"```\{toctree\}(.*?)```", text, re.S) + re.findall(
                r":::\{toctree\}(.*?):::", text, re.S
            )
            for block in blocks:
                for line in block.splitlines():
                    entry = line.strip()
                    if not entry or entry.startswith(":"):
                        continue
                    label = re.search(r"<([^>]+)>$", entry)
                    entry = label.group(1) if label else entry
                    if not entry.endswith(".md"):
                        entry += ".md"
                    self.assertEqual(page.name.endswith(".en.md"), entry.endswith(".en.md"),
                                     "language switch belongs outside navigation: %s" % page)
                    referenced.add((page.parent / entry).resolve())

        pages = {page.resolve() for page in docs.rglob("*.md")}
        orphans = sorted(
            page.relative_to(self.repo_root).as_posix()
            for page in pages - referenced - {(docs / root).resolve() for root in ("index.md", "index.en.md")}
        )
        self.assertEqual(
            orphans,
            [],
            "these pages are in no toctree, so the built site has no way to "
            "reach them; add them to their section index: %s" % orphans,
        )

        dangling = sorted(target.name for target in referenced if not target.exists())
        self.assertEqual(
            dangling, [], "these toctree entries name pages that do not exist: %s" % dangling
        )

    def test_repository_urls_are_checked_like_relative_links(self):
        """A github.com blob URL naming a local path must be resolved too.

        The checker skipped anything with a scheme, so 28 links pointing into
        this repository were unverified and four of them had rotted: they still
        named ``tests/core/test_complex*.py`` long after the layout move put
        those files under ``tests/type`` and ``tests/autograd``. A rule that has
        never been shown to fire is a rule nobody has checked, so both
        directions are exercised here.
        """
        import sys

        sys.path.insert(0, str(self.repo_root / "tools" / "docs"))
        import check_links

        base = "https://github.com/Jittor/jittor/blob/master/"
        source = self.repo_root / "docs" / "index.md"

        missing = check_links._resolve(
            self.repo_root, source, base + "tests/core/test_complex.py", "markdown"
        )
        self.assertIsNotNone(missing, "a rotted repository URL must be reported")
        self.assertIn("missing repository URL target", missing)

        present = check_links._resolve(
            self.repo_root, source, base + "tests/type/test_complex.py", "markdown"
        )
        self.assertIsNone(present, present)

        # An external reference is not this checker's to verify, and claiming
        # otherwise would make every third-party link a false failure.
        external = check_links._resolve(
            self.repo_root,
            source,
            "https://github.com/pytorch/pytorch/blob/main/README.md",
            "markdown",
        )
        self.assertIsNone(external, external)
        website = check_links._resolve(
            self.repo_root, source, "https://cg.cs.tsinghua.edu.cn/jittor/", "markdown"
        )
        self.assertIsNone(website, website)

    def test_pinned_repository_urls_use_git_history(self):
        checker_path = self.repo_root / "tools" / "docs" / "check_links.py"
        spec = spec_from_file_location("_jittor_docs_links", str(checker_path))
        checker = module_from_spec(spec)
        spec.loader.exec_module(checker)
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*arguments):
                return subprocess.run(
                    ("git",) + arguments, cwd=str(root), check=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    universal_newlines=True,
                ).stdout.strip()

            git("init")
            (root / "docs").mkdir()
            report = root / "docs" / "old report.md"
            report.write_text("Historical evidence\n", encoding="utf-8")
            git("add", "docs/old report.md")
            git("-c", "user.name=Documentation test", "-c",
                "user.email=docs@example.invalid", "commit", "-m", "Add report")
            revision = git("rev-parse", "HEAD")
            report.unlink()
            (root / "docs" / "new.md").write_text("Current page\n", encoding="utf-8")
            base = "https://github.com/Jittor/jittor/"

            def resolve(kind, ref, path):
                return checker._resolve(
                    root, root / "README.md",
                    base + kind + "/" + ref + "/" + path, "markdown",
                )

            self.assertIsNone(resolve("blob", revision, "docs/old%20report.md#evidence"))
            self.assertIsNone(resolve("tree", revision, "docs"))
            self.assertIn("missing repository URL target", resolve("blob", "master", "docs/old%20report.md"))
            self.assertIsNone(resolve("blob", "master", "docs/new.md"))
            self.assertIn("missing historical", resolve("blob", revision, "docs/new.md"))
            self.assertIn("tree URL names a Git blob", resolve("tree", revision, "docs/old%20report.md"))
            self.assertIn("blob URL names a Git tree", resolve("blob", revision, "docs"))
            self.assertIn("fetch-depth: 0", resolve("blob", "0" * 40, "docs/old%20report.md"))
            self.assertIn("escapes repository", resolve("blob", revision, "../outside.md"))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_check_links_handles_symlinked_repo_root(self):
        checker_path = self.repo_root / "tools" / "docs" / "check_links.py"
        spec = spec_from_file_location("_jittor_docs_links_symlink", str(checker_path))
        checker = module_from_spec(spec)
        spec.loader.exec_module(checker)
        with TemporaryDirectory() as directory:
            real_root = Path(directory) / "real-repo"
            (real_root / "docs").mkdir(parents=True)
            (real_root / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
            readme = real_root / "README.md"
            readme.write_text(
                "[Guide](docs/guide.md)\n"
                "[Repo](https://github.com/Jittor/jittor/blob/master/docs/guide.md)\n",
                encoding="utf-8",
            )
            link_root = Path(directory) / "linked-repo"
            try:
                os.symlink(str(real_root), str(link_root))
            except OSError as error:
                self.skipTest("cannot create symlink: %s" % error)

            self.assertEqual(checker.check(link_root, [link_root / "README.md"]), [])
            self.assertIn(
                "missing repository URL target",
                checker._resolve(
                    link_root, link_root / "README.md",
                    "https://github.com/Jittor/jittor/blob/master/docs/absent.md", "markdown",
                ),
            )
            self.assertIn(
                "escapes repository",
                checker._resolve(link_root, link_root / "README.md", "../outside.md", "markdown"),
            )


if __name__ == "__main__":
    unittest.main()
