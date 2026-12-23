"""Bridge Sphinx's RST-emitting autodoc directives into MyST documents."""

from __future__ import print_function

from docutils import nodes
from docutils.parsers.rst import directives
import ast
import csv
import re
import runpy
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
            if qualified == "jittor.Var":
                # Autodoc treats the extension's public re-export as data,
                # bypassing signature hooks and printing "alias of Var".
                signature = self.env.app.api_signatures[module_name][member][0]
                lines.append(".. py:class:: " + member + signature)
            else:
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
                    content.extend(_elementwise(self.env.app, module_name,
                                                signature["fullname"], self.env.docname.endswith('.en')))
                    content.extend(_functional_example(self.env.app, name, self.env.docname.endswith('.en')))
                    content.extend(_references(self.env, name))
        return result + _entries(self, module_name, rich_objects)


def _details(app, name, english):
    if (name in app.api_pages or name in app.api_aliases or
            name in app.functional_examples or name not in app.api_details):
        return []
    parameters, result, note, call = app.api_details[name]
    caption = 'Parameters and return value' if english else '参数与返回值'
    if not parameters:
        caption = 'Result and usage' if english else '返回值与用法'
    opening = '<details class="api-details" data-api="{}"><summary>{}</summary>'
    content = [nodes.raw('', opening.format(name, caption), format='html')]
    if call:
        usage = nodes.paragraph()
        usage += nodes.Text('Example call ' if english else '调用示例 ')
        usage += nodes.literal(text=call)
        content.append(usage)
    if parameters:
        fields = nodes.bullet_list()
        for key, pair in parameters:
            item = nodes.paragraph()
            item += nodes.literal(text=key)
            item += nodes.Text(' ' + pair[english])
            fields += nodes.list_item('', item)
        content.append(fields)
    content.append(nodes.paragraph(text=result[english], classes=['api-result']))
    if note:
        content.append(nodes.paragraph(text=note[english], classes=['api-note']))
    return content + [nodes.raw('', '</details>', format='html')]


def _references(env, name):
    english = env.docname.endswith('.en')
    links = []
    page_name = env.app.api_aliases.get(name, name)
    if page_name in env.app.api_pages:
        page = env.app.api_pages[page_name] + ('.en' if english else '')
        label = 'Parameters and examples' if english else '参数和示例'
        if page_name != name:
            label += ' (' + page_name + ')'
        links.append((label, env.app.builder.get_relative_uri(env.docname, page)))
    links.extend(_source_links(env.app, name, english))
    if not links:
        return []
    row = nodes.paragraph(classes=['api-sources'])
    for label, url in links:
        if row.children:
            row += nodes.Text(' · ')
        row += nodes.reference('', label, refuri=url)
    return _details(env.app, name, english) + [row]


def _source_links(app, name, english):
    source = app.api_locations.get(name)
    if not source:
        raise ValueError("No implementation, binding or declaration for " + name)
    path, lineno = source
    label = ('Type declaration' if english else '类型声明') if path.endswith('.pyi') else (
        ('Binding' if english else '绑定入口') if path.endswith(('.h', '.cc')) else
        ('Source' if english else '实现源码'))
    if path.startswith('src/ops/') and path.endswith('_op.cc'):
        label = 'Operator' if english else '算子实现'
    if path.endswith('compat/torch/native_api.py') and name.startswith('torch.'):
        label = 'Dispatcher' if english else '分派入口'
    url = 'https://github.com/Jittor/jittor/blob/'
    if not app.api_revision:
        return [(label, url + 'master/' + path)]
    return [(label, '{}{}/{}#L{}'.format(url, app.api_revision, path, lineno)),
            ('Latest' if english else '最新版本', url + 'master/' + path)]


def _elementwise(app, module, name, english):
    """Show only examples verified for the current frontend and spelling."""
    if module not in ('jittor', 'jittor.ops', 'jittor.Var', 'torch', 'torch.Tensor'):
        return []
    torch = module.startswith('torch')
    example = app.math_examples.get(('torch_names' if torch else 'names', name))
    if example is None:
        return []
    inputs, output, zh, en = example
    binary = len(inputs) == 2
    method = module in ('jittor.Var', 'torch.Tensor')
    tensor = 'Tensor' if torch else 'Var'
    if binary:
        argument = ('x and y are tensors with broadcastable shapes.' if english else
                    '输入张量 x 和 y 的形状必须能够广播。')
        shape = 'The output follows broadcasting.' if english else '输出形状由广播规则决定。'
    else:
        argument = ('Each element of tensor x is transformed independently.' if english else
                    '逐个处理输入张量 x 的元素。')
        shape = 'The output has the same shape as x.' if english else '输出与 x 形状相同。'
    params = nodes.paragraph(text=argument + ' ' + (en if english else zh))
    result = nodes.paragraph(text=('Returns a {}. ' if english else '返回 {}。').format(tensor) + shape)
    if torch:
        lines = ['from jittor.compat.shim import activate', 'activate()', 'import torch', '']
        construct = 'torch.tensor({}, dtype=torch.float32, device="cpu")'
    else:
        lines = ['import jittor as jt', '', 'jt.flags.use_cuda = 0']
        construct = 'jt.array({}, dtype="float32")'
    for var, values in zip(('x', 'y'), inputs):
        lines.append(var + ' = ' + construct.format(values))
    if method:
        call = 'x.{}({})'.format(name, 'y' if binary else '')
    else:
        owner = module.replace('jittor', 'jt')
        call = '{}.{}({})'.format(owner, name, 'x, y' if binary else 'x')
    lines.extend(['result = ' + call, 'print(result.tolist())'])
    code = '\n'.join(lines)
    block = nodes.literal_block(code, code, language='python')
    caption = 'Run the CPU example' if english else '查看可运行的 CPU 示例'
    begin = nodes.raw('', '<details class="api-example" data-api="{}.{}"><summary>{}</summary>'.format(
        module, name, caption), format='html')
    expected = nodes.paragraph()
    expected += nodes.Text('Expected values (FP32 input) ' if english else '参考值（FP32 输入）')
    expected += nodes.literal(text=str(output))
    if torch and name in ('div', 'divide') and not method:
        text = ('With rounding_mode="trunc", quotients round toward zero. "floor" rounds down. '
                'Use the returned tensor. This version accepts out but leaves the destination unchanged.'
                if english else 'rounding_mode="trunc" 向零取整，"floor" 向下取整。'
                '当前版本接受 out 参数但不会写入目标张量，请接收调用的返回值。')
        params += nodes.Text(' ' + text)
    return [params, result, begin, block, expected, nodes.raw('', '</details>', format='html')]


def _functional_example(app, qualified, english):
    example = app.functional_examples.get(qualified)
    if not example:
        return []
    caption = ('Parameters, return value and CPU example' if english
               else '参数、返回值与 CPU 示例')
    opening = '<details class="api-example" data-api="{}"><summary>{}</summary>'
    begin = nodes.raw('', opening.format(qualified, caption), format='html')
    parameters = nodes.bullet_list()
    for argument, descriptions in example['parameters'].items():
        text = nodes.paragraph()
        text += nodes.literal(text=argument)
        text += nodes.Text(' ' + descriptions[english])
        parameters += nodes.list_item('', text)
    code = example['code']
    expected = nodes.paragraph()
    expected += nodes.Text('Expected values (FP32 input) ' if english else '参考值（FP32 输入）')
    expected += nodes.literal(text=str(example['expected']))
    return [begin, nodes.paragraph(text=example['explanation'][english]), parameters,
            nodes.paragraph(text=example['result'][english]),
            nodes.literal_block(code, code, language='python'), expected,
            nodes.raw('', '</details>', format='html')]


def _load_functional_examples(app, root):
    examples = runpy.run_path(str(root / '_functional_examples.py'))['EXAMPLES']
    for qualified, example in examples.items():
        module, key = qualified.rsplit('.', 1)
        signature = app.api_signatures[module][key][0]
        expected, _ = _call_contract(_clean_signature(signature))
        if list(example['parameters']) != expected:
            raise ValueError('Update parameters for {} to match {}'.format(qualified, signature))
        for pair in (example['explanation'], example['result'], *example['parameters'].values()):
            if len(pair) != 2 or not all(pair):
                raise ValueError('Missing translation for ' + qualified)
    return examples


def _entries(directive, module, skip=()):
    env = directive.env
    for filename in ('api/descriptions.tsv', 'api/elementwise.tsv', 'api/details.tsv',
                     '_api_details.py', '_api_catalog.py',
                     '_functional_examples.py'):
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
        for alternate in env.app.api_overloads.get(qualified, ()):
            container += nodes.paragraph('', '', nodes.literal(text=qualified + alternate))
        container += nodes.paragraph(text=_description(env.app, qualified, english))
        container.extend(_elementwise(env.app, module, name, english))
        container.extend(_functional_example(env.app, qualified, english))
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
    app.api_overloads = {}
    app.api_reexports = []
    for package in ('jittor', 'torch'):
        modules = sorted(n for n in names if n.split('.')[0] == package)
        if modules:
            command = [sys.executable, str(root / '_api_catalog.py'), '--with-reexports', *modules]
            result = subprocess.check_output(command, text=True)
            catalog = json.loads(result.splitlines()[-1])
            app.api_signatures.update(catalog['pages'])
            app.api_overloads.update(catalog['overloads'])
            app.api_reexports.extend(catalog['reexports'])
    app.api_descriptions = {}
    with (root / 'api' / 'descriptions.tsv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            for name in row['names'].split():
                if name in app.api_descriptions or not row['zh'] or not row['en']:
                    raise ValueError('Duplicate or incomplete API description: ' + name)
                app.api_descriptions[name] = (row['zh'], row['en'])


    app.functional_examples = _load_functional_examples(app, root)
    app.math_examples = {}
    with (root / 'api' / 'elementwise.tsv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            values = (json.loads(row['inputs']), json.loads(row['output']), row['zh'], row['en'])
            for column in ('names', 'torch_names'):
                for name in row[column].split():
                    if (column, name) in app.math_examples or not row['en'] or not row['zh']:
                        raise ValueError('Invalid operator example: ' + name)
                    app.math_examples[column, name] = values
    _index_sources(app, root)
    load_details = runpy.run_path(str(root / '_api_details.py'))['load_details']
    signatures = {module + '.' + key: _clean_signature(info[0])
                  for module, items in app.api_signatures.items() for key, info in items.items()}
    app.api_details = load_details(root / 'api' / 'details.tsv', signatures, app.api_reexports)


def _generated_sources(repo):
    """Resolve generated types and renamed callables by declaration, never line constants."""
    entries = {}

    def declarations(filename, pattern, modules):
        for number, line in enumerate((repo / filename).read_text(encoding='utf-8').splitlines(), 1):
            match = re.search(pattern, line)
            if match:
                for module in modules:
                    entries[module + '.' + match[1]] = filename, number

    declarations('src/utils/jit_utils.cc', r'add_error_class\(m, "(Jittor\w*Error)"', ['jittor'])
    declarations('python/jittor/linalg/results.py', r'^(SVD|INVEX) = ', ['jittor.linalg', 'torch.linalg'])
    declarations('compat/torch/types.py', r'^(SymInt|SymBool|SymFloat) = ', ['torch'])
    declarations('python/jittor/nn/functional/activation.py', r'^def (silu)\(', ['torch.nn.functional'])
    declarations('compat/torch/frontend.py', r'(?:return |tensor_type = )_TensorMeta\("(Tensor)"', ['torch'])
    declarations('compat/torch/installers/distributed.py',
                 r'dist\.(GroupMember|group) = type\(', ['torch.distributed'])
    declarations('src/runtime/init.h', r'@pyjt\(set_seed, (seed)\)', ['jittor'])
    declarations('python/jittor/build/codegen.py', r'@pyjt\((Flags)\)', ['jittor'])
    declarations('src/third_party/miniz.h', r'@pyjt\((ZipFile)\)', ['jittor'])
    declarations('src/core/var_holder.h', r'^// @pyjt\((sync|fetch_sync)\)', ['jittor'])
    declarations('src/core/var_holder.h', r'@pyjt\((dlpack|dlpack_device|release_from_holders)\)',
                 ['torch.Tensor'])
    declarations('src/core/var_holder.h', r'@pyjt\((Var)\)', ['torch.nn.init'])
    declarations('src/ops/unary_op.cc', r'^    "(bool|float16|float32|float64|int32)",',
                 ['jittor', 'jittor.ops', 'jittor.Var'])
    declarations('src/ops/unary_op.cc', r'^    "(erf|erfinv)",', ['torch.special'])
    declarations('python/jittor/_core/var.py', r'^Var\.(long|int|float|double|half) = ', ['jittor.Var'])
    declarations('python/jittor/_core/var.py', r'^(int|float|double|half|origin_reshape|origin_transpose) = ',
                 ['jittor'])

    declarations('python/jittor/_core/var.py', r'^Var\.(astype|ne|detach_inplace) = ', ['jittor.Var'])
    declarations('python/jittor/ops/tensor_ops.py', r'^Var\.(expand_as) = ', ['jittor.Var'])

    # Var methods may have a same-named global function. Limit inherited
    # bindings to member declarations on the holder itself.
    for number, text in enumerate((repo / 'src/core/var_holder.h').read_text().splitlines(), 1):
        match = re.match(r'^\s+// @pyjt\(([\w, ]+)\)', text)
        if match:
            for key in match[1].split(','):
                for owner in ('jittor.Var', 'torch.Tensor'):
                    entries.setdefault(owner + '.' + key.strip(), ('src/core/var_holder.h', number))

    # A composite operator may be exported as a function, a method, or both.
    for path in sorted((repo / 'src/ops').rglob('*_op.cc')):
        name = path.stem[:-3]
        for number, text in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if re.match(r'^(\w+Op)::\1\(', text):
                for namespace in ('jittor', 'jittor.ops', 'jittor.Var', 'torch.Tensor'):
                    entries[namespace + '.' + name] = path.relative_to(repo).as_posix(), number
                break
    return entries


def _reference_aliases(groups, pages):
    """Keep dedicated pages authoritative and avoid ambiguous redirections."""
    aliases = {}
    for group in groups:
        targets = [name for name in group if name in pages]
        if len(targets) == 1:
            aliases.update((name, targets[0]) for name in group if name not in pages)
    return aliases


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

    app.api_aliases = _reference_aliases(app.api_reexports, app.api_pages)

    # Registration declarations are useful source targets for C++ callables.
    # Only link a name when its registration in the corresponding frontend is unique.
    registrations = {}
    operators = {}
    headers = sorted((repo / 'src').rglob('*.h'))
    fast_bindings = sorted((repo / 'src/bindings/pyjt').rglob('*.cc'))
    for path in headers + fast_bindings:
        if 'third_party' in path.parts or 'tests' in path.parts:
            continue
        for line, text in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if path.name.endswith('_op.h'):
                constructor = re.match(r'\s*// @pybind\(([\w, ]+)\)', text)
                if constructor:
                    for key in constructor[1].split(','):
                        operators.setdefault(key.strip(), (path.relative_to(repo).as_posix(), line))
            native = re.search(r'//\s*@pyjt\(([\w, ]+)\)', text)
            torch = re.search(r'(?:\{|^)\s*"(\w+)",\s*reinterpret_cast<PyCFunction>', text)
            if not native and not torch:
                continue
            for key in (native or torch)[1].split(','):
                frontend = 'jittor' if native else 'torch'
                registrations.setdefault((frontend, key.strip()), []).append(
                    (path.relative_to(repo).as_posix(), line))

    # Unary/binary/reduction aliases are registered by the operator generator.
    for stem in ('unary', 'binary', 'reduce'):
        path = repo / 'src/ops' / (stem + '_op.cc')
        for line, text in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            names = re.match(r'\s*// @pybind\(([\w, ]+)\)', text)
            entry = re.match(r'^\s*"(\w+)",\s*$', text)
            if entry:
                key = ('reduce_' if stem == 'reduce' else '') + entry[1]
                operators.setdefault(key, (path.relative_to(repo).as_posix(), line))
            if names:
                for key in names[1].split(','):
                    operators[key.strip()] = path.relative_to(repo).as_posix(), line
    generated = _generated_sources(repo)
    aliases = {
        'torch.clip': 'clamp', 'torch.concat': 'cat', 'torch.concatenate': 'cat',
        'jittor.dtype': 'NanoString',
    }
    app.api_locations = {}
    for module, entries in app.api_signatures.items():
        for key, (_, _, source) in entries.items():
            qualified = module + '.' + key
            if not source or source[0].endswith('.pyi'):
                bound_name = aliases.get(qualified, key)
                candidates = registrations.get((module.split('.')[0], bound_name), ())
                if len(candidates) == 1:
                    source = candidates[0]
                elif qualified in generated:
                    source = generated[qualified]
                elif qualified in ('jittor.ne', 'jittor.misc.ne'):
                    source = operators.get('not_equal')
                elif source and key in operators:
                    source = operators[key]
            if source:
                path, line = source
                if path.startswith(('python/jittor/backends/', 'python/jittor/compat/')):
                    path = path[len('python/jittor/'):]
                if (repo / path).is_file():
                    app.api_locations[module + '.' + key] = path, line


    for alias, original in (
        ('torch.OutOfMemoryError', 'jittor.JittorOutOfMemoryError'),
        ('torch.cuda.OutOfMemoryError', 'jittor.JittorOutOfMemoryError'),
        ('torch.Var', 'torch.Tensor'),
        ('torch.autograd.Variable', 'torch.Tensor'),
        ('torch.Tensor.astype', 'jittor.Var.astype'),
        ('torch.Tensor.detach_inplace', 'jittor.Var.detach_inplace'),
    ):
        if original in app.api_locations:
            app.api_locations[alias] = app.api_locations[original]


def _call_contract(signature):
    """Compare parameter order, calling convention and defaults without evaluating code."""
    args = ast.parse('def f' + signature + ': pass').body[0].args
    # Ignore annotations, which may include wheel-specific names, and the bound
    # receiver of a method. Preserve /, *, the parameter names and all defaults.
    positional = list(getattr(args, 'posonlyargs', [])) + args.args
    if positional and positional[0].arg in ('self', 'cls'):
        if getattr(args, 'posonlyargs', []):
            args.posonlyargs.pop(0)
        else:
            args.args.pop(0)
        positional = positional[1:]
    parameters = positional + ([args.vararg] if args.vararg else []) + args.kwonlyargs
    if args.kwarg:
        parameters.append(args.kwarg)
    for arg in parameters:
        arg.annotation = None
    return [arg.arg for arg in parameters], ast.dump(args)


def _render_reference(app, docname, source):
    if not docname.startswith('api/reference/'):
        return
    name = source[0].splitlines()[0][2:]
    module, key = name.rsplit('.', 1)
    signature = app.api_signatures[module][key][0]
    # Compare the rendered parameter table with the actual installed frontend.
    clean = _clean_signature(signature)
    expected, contract = _call_contract(clean)
    declaration = re.search(r'^`(?:class )?' + re.escape(name) + r'(\(.*\)(?: -> [^`]+)?)`$', source[0], re.M)
    if not declaration or _call_contract(declaration[1])[1] != contract:
        raise ValueError('{}: update the signature of {} to match {}'.format(docname, name, clean))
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
    header = ' · '.join('[{}]({})'.format(label, url) for label, url in links)
    other_names = sorted(alias for alias, target in app.api_aliases.items() if target == name)
    if other_names:
        label = ('Also available as ' if docname.endswith('.en') else '同一接口也可写作 ')
        header += '\n\n' + label + ' · '.join('`' + alias + '`' for alias in other_names)
    source[0] = source[0].replace('<!-- implementation -->', header)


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
    signature = re.sub(r'<built-in function (\w+)>', r'\1', signature)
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
