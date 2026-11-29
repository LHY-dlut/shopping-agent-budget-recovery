"""Run selected CPU regressions with pinned local config sources and repo tests namespace."""
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'upstream'
sys.path[:0] = [str(REPO), str(REPO / 'src'), str(HERE), str(HERE / '.deps')]
namespace = types.ModuleType('tests')
namespace.__path__ = [str(REPO / 'tests')]
sys.modules['tests'] = namespace
# The simulator exposes another top-level ``scripts`` package.  Keep repository
# CLI tests bound to the actual repository scripts, even after simulator imports.
scripts_namespace = types.ModuleType('scripts')
scripts_namespace.__path__ = [str(REPO / 'scripts')]
sys.modules['scripts'] = scripts_namespace

if __name__ == '__main__':
    import pytest
    raise SystemExit(pytest.main(sys.argv[1:]))
