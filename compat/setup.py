"""Package the optional frontend without importing or compiling Jittor."""

from pathlib import Path

from setuptools import Distribution, find_packages, setup
from setuptools.command.build_py import build_py


class CompatDistribution(Distribution):
    def iter_distribution_names(self):
        # top_level.txt is queried before import by downstream libraries.
        # The editable finder can resolve torch, but only PyTorch or the
        # activated shim should report its version to metadata consumers.
        for name in super().iter_distribution_names():
            if name != "torch":
                yield name


class BuildCompatPython(build_py):
    # Editable installs already provide the logical "torch" package via a
    # finder after PathFinder. In a wheel, put the same entry behind a path
    # appended by site.py so an installed PyTorch always owns site/torch.
    entry = ("jittor", "compat", "shim", "_entry")

    def get_module_outfile(self, build_dir, package, module):
        if tuple(package) == ("torch",) and not getattr(self, "editable_mode", False):
            package = list(self.entry) + ["torch"]
        return super().get_module_outfile(build_dir, package, module)

    def run(self):
        super().run()
        if self.dry_run or getattr(self, "editable_mode", False):
            return
        root = Path(self.build_lib)
        if (root / "torch").exists():
            raise RuntimeError("Stale top-level torch package in build output. Use a clean build directory.")
        (root / "jittor_compat_entry.pth").write_bytes(("/".join(self.entry) + "\n").encode("ascii"))

    def find_package_modules(self, package, package_dir):
        # PEP 517 invokes setup through an in-memory wrapper, so setuptools'
        # implicit setup-script exclusion differs from direct setup.py builds.
        return [
            entry for entry in super().find_package_modules(package, package_dir)
            if entry[:2] != ("jittor.compat", "setup")
        ]


# The public torch entry and deploy both use resources/torch/__init__.py.
# Exclude its internal spelling so it is an entrypoint, not a second API owner.
packages = find_packages(".", exclude=("shim.resources.torch", "shim.resources.torch.*", "tests", "tests.*"))
setup(
    distclass=CompatDistribution,
    packages=["jittor.compat", "torch"] + ["jittor.compat." + name for name in packages],
    cmdclass={"build_py": BuildCompatPython},
)
