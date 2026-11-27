"""测试包：保证仓库根在 sys.path 上，使 inspect_materials 可被发现。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
