import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 单测不连库；API 测试在自身模块内再覆盖连接变量。
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://studio@/workbench?host=/tmp")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6399/0")
os.environ.setdefault("JWT_SECRET", "local_demo_only_replace_before_using_2026")
os.environ.setdefault("JWT_ISSUER", "yangfan-50-engraver-bits")
os.environ.setdefault("SEED_DEMO", "false")
