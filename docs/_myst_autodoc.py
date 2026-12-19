"""Bridge Sphinx's RST-emitting autodoc directives into MyST documents."""

from __future__ import print_function

from docutils import nodes
from docutils.parsers.rst import directives
import ast
import csv
import re
import subprocess
import sys
import importlib
import inspect
import json
from myst_parser.mdit_to_docutils.base import make_document
from myst_parser.mocking import MockRSTParser
from pathlib import Path
from sphinx import addnodes
from sphinx.ext.autodoc.directive import DummyOptionSpec
from sphinx.util.docutils import SphinxDirective


_AUTODOC_NAMES = ("automodule", "autoclass", "autodata", "autofunction")
_ALIAS_PREFIX = "jittor-rst-"


def _directive_alias(name, directive_class):
    class RstDirectiveAlias(directive_class):
        def run(self):
            self.name = name
            return super(RstDirectiveAlias, self).run()

    RstDirectiveAlias.__name__ = "Rst{}Alias".format(name.title())
    return RstDirectiveAlias


class RstDirectiveBridge(SphinxDirective):
    """Reconstruct one directive and parse it with MyST's isolated RST parser."""

    required_arguments = 0
    optional_arguments = 1
    final_argument_whitespace = True
    has_content = True
    option_spec = DummyOptionSpec()

    def _source(self):
        argument = " " + self.arguments[0] if self.arguments else ""
        lines = [".. {}{}::{}".format(_ALIAS_PREFIX, self.name, argument)]
        for key, value in self.options.items():
            option = "   :{}:".format(key)
            if value is not None:
                option += " {}".format(value)
            lines.append(option)
        if self.content:
            lines.append("")
            lines.extend("   " + line for line in self.content)
        return "\n".join(lines) + "\n"

    def run(self):
        document = self.state.document
        nested = make_document()
        nested["source"] = document["source"]
        nested.settings = document.settings
        nested.reporter = document.reporter
        source = "\n" * max(self.lineno - 1, 0) + self._source()
        MockRSTParser().parse(source, nested)
        for node in nested:
            if node.get("names"):
                document.note_explicit_target(node, node)
        return list(nested.children)


def _local_api_targets(result, document):
    """Retain translated signature anchors without registering domain objects."""
    for root in result:
        for signature in root.findall(addnodes.desc_signature):
            fullname = signature.get("fullname")
            if not fullname:
                continue
            module = signature.get("module")
            identifier = (module + "." if module else "") + fullname
            # Overloaded signatures share one public anchor on a page.
            if identifier not in document.ids:
                signature["ids"].append(identifier)
                document.note_explicit_target(signature)


def _public_members(module_name):
    module = importlib.import_module(module_name)
    declared = getattr(module, "__all__", None)
    names = declared if declared is not None else vars(module)
    members = []
    for name in names:
        if declared is None and name.startswith("_"):
            continue
        value = getattr(module, name)
        origin = getattr(value, "__module__", "") or ""
        type_origin = getattr(type(value), "__module__", "") or ""
        module_origin = getattr(value, "__name__", "") if inspect.ismodule(value) else ""
        jittor_owned = any(
            candidate in ("jittor", "jittor_core")
            or candidate.startswith(("jittor.", "jittor_core."))
            for candidate in (origin, type_origin, module_origin)
        )
        if declared is None and not jittor_owned:
            continue
        if inspect.isclass(value):
            directive = "autoclass"
        elif inspect.isroutine(value):
            directive = "autofunction"
        else:
            directive = "autodata"
        members.append((name, value, directive))
    return sorted(members, key=lambda item: (item[0].lower(), item[0]))


class PublicAutomoduleBridge(RstDirectiveBridge):
    """Render stable API objects richly with a localized reference for other callables."""

    required_arguments = 1

    def _rich_objects(self, module_name):
        inventory_path = Path(self.env.srcdir) / "api" / "inventory.json"
        self.env.note_dependency(str(inventory_path))
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        # Both language pages document the same API objects; the inventory
        # stores only canonical (Chinese-default) docnames.
        docname = self.env.docname
        if docname.endswith(".en"):
            docname = docname[:-3]
        for page in inventory["pages"]:
            if page["docname"] == docname:
                return {name for name in page["objects"] if name.rsplit(".", 1)[0] == module_name}
        raise RuntimeError("API inventory has no page for {}".format(self.env.docname))

    def _source(self):
        module_name = self.arguments[0]
        members = _public_members(module_name)
        if not members:
            raise RuntimeError("no public API members found for {}".format(module_name))
        rich_objects = self._rich_objects(module_name)
        discovered = {module_name + "." + member for member, _value, _directive in members}
        missing = sorted(rich_objects - discovered)
        if missing:
            raise RuntimeError("stable API objects are not publicly exported: {}".format(missing))
        translated = self.env.docname.endswith(".en")
        lines = [".. py:module:: {}".format(module_name)]
        if translated:
            lines.append("   :no-index:")
        lines.append("")
        for member, _value, directive in members:
            qualified = module_name + "." + member
            if qualified not in rich_objects:
                continue
            lines.append(".. {}{}:: {}".format(_ALIAS_PREFIX, directive, qualified))
            if translated:
                lines.append("   :no-index:")
            lines.append("")
        return "\n".join(lines) + "\n"

    def run(self):
        module_name = self.arguments[0]
        rich_objects = self._rich_objects(module_name)
        result = super(PublicAutomoduleBridge, self).run()
        if self.env.docname.endswith(".en"):
            _local_api_targets(result, self.state.document)
        for root in result:
            for content in root.findall(addnodes.desc_content):
                signature = content.parent.next_node(addnodes.desc_signature)
                if signature is not None and signature.get("fullname"):
                    name = module_name + "." + signature["fullname"]
                    content.extend(_references(self.env, name))
        return result + _entries(self, module_name, rich_objects)


def _references(env, name):
    english = env.docname.endswith('.en')
    links = []
    if name in env.app.api_pages:
        page = env.app.api_pages[name] + ('.en' if english else '')
        links.append(('Parameters and examples' if english else '参数和示例',
                      env.app.builder.get_relative_uri(env.docname, page)))
    links.extend(_source_links(env.app, name, english))
    if not links:
        return []
    row = nodes.paragraph(classes=['api-sources'])
    for label, url in links:
        if row.children:
            row += nodes.Text(' · ')
        row += nodes.reference('', label, refuri=url)
    return [row]


def _source_links(app, name, english):
    source = app.api_locations.get(name)
    if not source:
        return []
    path, lineno = source
    label = ('Type declaration' if english else '类型声明') if path.endswith('.pyi') else (
        ('Binding' if english else '绑定入口') if path.endswith(('.h', '.cc')) else
        ('Source' if english else '实现源码'))
    if path.endswith('compat/torch/native_api.py') and name.startswith('torch.'):
        label = 'Dispatcher' if english else '分派入口'
    url = 'https://github.com/Jittor/jittor/blob/'
    if not app.api_revision:
        return [(label, url + 'master/' + path)]
    return [(label, '{}{}/{}#L{}'.format(url, app.api_revision, path, lineno)),
            ('Latest' if english else '最新版本', url + 'master/' + path)]


def _entries(directive, module, skip=()):
    env = directive.env
    for filename in ('api/descriptions.tsv', '_api_catalog.py'):
        env.note_dependency(str(Path(env.srcdir) / filename))
    result = []
    english = env.docname.endswith('.en')
    letters = {}
    for name, (signature, kind, _) in env.app.api_signatures[module].items():
        qualified = module + '.' + name
        if qualified in skip:
            continue
        # Sphinx search and intersphinx need one canonical target per object.
        if not english:
            env.get_domain('py').note_object(qualified, kind, qualified, location=directive.get_location())
        letters.setdefault(name[0].upper(), qualified)
        container = nodes.container(classes=['api-public-export'], ids=[qualified])
        heading = nodes.paragraph()
        heading += nodes.literal(text=qualified + _clean_signature(signature))
        heading += nodes.reference('', ' ¶', refuri='#' + qualified, classes=['api-permalink'])
        container += heading
        container += nodes.paragraph(text=_description(env.app, qualified, english))
        container.extend(_references(env, qualified))
        result.append(container)
    if len(result) >= 40:
        jumps = nodes.paragraph(classes=['api-letters'])
        jumps += nodes.Text('Jump to: ' if english else '按首字母跳转：')
        for letter, target in letters.items():
            jumps += nodes.reference('', letter, refuri='#' + target)
            jumps += nodes.Text(' ')
        result.insert(0, jumps)
    return result


class ApiList(SphinxDirective):
    """Document methods and modules which cannot be imported in the builder."""

    required_arguments = 1

    def run(self):
        return _entries(self, self.arguments[0])


def _load_catalog(app):
    """Read declared modules from the pages. Torch activation must stay isolated."""
    root = Path(app.srcdir)
    sources = [path for path in (root / 'api').glob('*.md') if not path.name.endswith('.en.md')]
    names = {name for path in sources for name in re.findall(
        r'^:::{(?:autopublicmodule|apilist)} (\S+)', path.read_text(encoding='utf-8'), re.M
    )}
    app.api_signatures = {}
    for package in ('jittor', 'torch'):
        modules = sorted(n for n in names if n.split('.')[0] == package)
        if modules:
            command = [sys.executable, str(root / '_api_catalog.py'), *modules]
            result = subprocess.check_output(command, text=True)
            app.api_signatures.update(json.loads(result.splitlines()[-1]))
    app.api_descriptions = {}
    with (root / 'api' / 'descriptions.tsv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            for name in row['names'].split():
                if name in app.api_descriptions or not row['zh'] or not row['en']:
                    raise ValueError('Duplicate or incomplete API description: ' + name)
                app.api_descriptions[name] = (row['zh'], row['en'])


    _index_sources(app, root)


def _index_sources(app, root):
    repo = root.parent
    app.api_revision = None
    if (repo / '.git').exists():
        app.api_revision = subprocess.check_output(
            ['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    app.api_pages = {}
    for page in sorted((root / 'api/reference').glob('*.md')):
        if not page.name.endswith('.en.md'):
            title = page.read_text(encoding='utf-8').splitlines()[0]
            app.api_pages[title[2:]] = page.relative_to(root).with_suffix('').as_posix()

    # Registration declarations are useful source targets for C++ callables.
    # Only link a name when its registration in the corresponding frontend is unique.
    registrations = {}
    headers = sorted((repo / 'src').rglob('*.h'))
    fast_bindings = sorted((repo / 'src/bindings/pyjt/fast').glob('*.cc'))
    for path in headers + fast_bindings:
        if 'third_party' in path.parts or 'tests' in path.parts:
            continue
        for line, text in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            native = re.search(r'//\s*@pyjt\(([\w, ]+)\)', text)
            torch = re.search(r'\{\s*"(\w+)",\s*reinterpret_cast<PyCFunction>', text)
            if not native and not torch:
                continue
            for key in (native or torch)[1].split(','):
                frontend = 'jittor' if native else 'torch'
                registrations.setdefault((frontend, key.strip()), []).append(
                    (path.relative_to(repo).as_posix(), line))

    # Unary/binary/reduction aliases are registered by the operator generator.
    operators = {}
    for stem in ('unary', 'binary', 'reduce'):
        path = repo / 'src/ops' / (stem + '_op.cc')
        for line, text in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            names = re.match(r'\s*// @pybind\(([\w, ]+)\)', text)
            if names:
                for key in names[1].split(','):
                    operators[key.strip()] = path.relative_to(repo).as_posix(), line
    app.api_locations = {}
    for module, entries in app.api_signatures.items():
        for key, (_, _, source) in entries.items():
            if not source or source[0].endswith('.pyi'):
                candidates = registrations.get((module.split('.')[0], key), ())
                if len(candidates) == 1:
                    source = candidates[0]
                elif source and key in operators:
                    source = operators[key]
            if source:
                path, line = source
                if path.startswith(('python/jittor/backends/', 'python/jittor/compat/')):
                    path = path[len('python/jittor/'):]
                if (repo / path).is_file():
                    app.api_locations[module + '.' + key] = path, line


def _render_reference(app, docname, source):
    if not docname.startswith('api/reference/'):
        return
    name = source[0].splitlines()[0][2:]
    module, key = name.rsplit('.', 1)
    signature = app.api_signatures[module][key][0]
    # Compare the rendered parameter table with the actual installed frontend.
    clean = _clean_signature(signature)
    parsed = ast.parse('def f' + clean + ': pass').body[0].args
    parameters = list(getattr(parsed, 'posonlyargs', [])) + parsed.args
    if parsed.vararg:
        parameters.append(parsed.vararg)
    parameters.extend(parsed.kwonlyargs)
    if parsed.kwarg:
        parameters.append(parsed.kwarg)
    expected = [arg.arg for arg in parameters if arg.arg not in ('self', 'cls')]
    section = re.split(r'^## (?:Parameters|参数)\s*$', source[0], maxsplit=1, flags=re.M)
    if len(section) != 2:
        raise ValueError('Missing parameter section for ' + name)
    table = section[1].split('\n## ', 1)[0]
    documented = re.findall(r'^\|\s*`\*{0,2}(\w+)`\s*\|', table, re.M)
    if expected != documented:
        raise ValueError('{} parameters: expected {}, documented {}'.format(name, expected, documented))
    links = _source_links(app, name, docname.endswith('.en'))
    if not links or '<!-- implementation -->' not in source[0]:
        raise ValueError('Missing implementation for ' + name)
    source[0] = source[0].replace('<!-- implementation -->', ' · '.join(
        '[{}]({})'.format(label, url) for label, url in links))


def _description(app, qualified, english):
    name = qualified.rsplit('.', 1)[-1]
    for key in (qualified, name):
        if key in app.api_descriptions:
            return app.api_descriptions[key][english]
    if name.endswith('_') and name[:-1] in app.api_descriptions:
        text = app.api_descriptions[name[:-1]][english]
        return text + (' Updates the input in place.' if english else '直接写回原张量。')
    raise ValueError('Add a bilingual entry to api/descriptions.tsv for ' + qualified)


def _localized_docstring(app, what, name, obj, options, lines):
    if what in ('function', 'class') and app.env.docname.startswith('api/'):
        lines[:] = [_description(app, name, app.env.docname.endswith('.en'))]


def _clean_signature(signature):
    if not signature:
        return signature
    signature = re.sub(r"['\"][^'\"]*/\.cache/jittor/[^'\"]*['\"]", '...', signature)
    return re.sub(r'<[^>]* at 0x[\da-fA-F]+>', '...', signature)


def _public_signature(app, what, name, obj, options, signature, annotation):
    return _clean_signature(signature), annotation


def _register_bridges(app, config):
    del app, config
    for name in _AUTODOC_NAMES + ("autosummary",):
        directive_class = directives._directives.get(name)
        if directive_class is None:
            raise RuntimeError("Sphinx did not register the {} directive".format(name))
        alias = _directive_alias(name, directive_class)
        directives.register_directive(_ALIAS_PREFIX + name, alias)
        directives.register_directive(name, RstDirectiveBridge)
    directives.register_directive("apilist", ApiList)
    directives.register_directive("autopublicmodule", PublicAutomoduleBridge)


def setup(app):
    app.connect("builder-inited", _load_catalog)
    app.connect("source-read", _render_reference)
    app.connect("autodoc-process-docstring", _localized_docstring, priority=100)
    app.connect("autodoc-process-signature", _public_signature)
    app.connect("config-inited", _register_bridges, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
