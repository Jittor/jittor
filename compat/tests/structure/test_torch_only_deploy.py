"""Optional provider deployment is explicit, never a fake availability signal."""
import tempfile
import unittest
from pathlib import Path
import importlib.util
_spec = importlib.util.spec_from_file_location("source_bound_deploy", Path(__file__).parents[2] / "shim/deploy.py")
deploy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(deploy)

class TestTorchOnlyDeploy(unittest.TestCase):
    def test_torch_only_copies_real_frontend_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'site'
            deploy.deploy(root, include_optional_stubs=False)
            self.assertEqual((root/'torch/__init__.py').read_bytes(),
                             (deploy.resources_root()/'torch/__init__.py').read_bytes())
            self.assertTrue(list(root.glob('torch-*.dist-info/METADATA')))
            self.assertFalse((root/'torchvision').exists())
            self.assertFalse((root/'torchaudio').exists())
            self.assertFalse((root/'flash_attn').exists())
            self.assertFalse(list(root.glob('flash_attn-*.dist-info')))
            self.assertEqual(deploy.check(root, include_optional_stubs=False)[1], [])

    def test_previous_default_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'site'
            deploy.deploy(root)
            self.assertTrue((root/'torchvision/__init__.py').exists())
            self.assertTrue((root/'torchaudio/__init__.py').exists())
            self.assertTrue(list(root.glob('flash_attn-*.dist-info/METADATA')))
            self.assertEqual(deploy.check(root)[1], [])

    def test_installed_optional_provider_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'site'; original=root/'torchvision/__init__.py'
            original.parent.mkdir(parents=True);original.write_text('installed provider bytes\n')
            deploy.deploy(root, include_optional_stubs=False)
            self.assertEqual(original.read_text(),'installed provider bytes\n')

    def test_option_is_strict_boolean(self):
        for value in (0,1,'false',None):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(TypeError):
                    deploy.deploy(Path(directory)/'site', include_optional_stubs=value)

if __name__=='__main__':unittest.main()
