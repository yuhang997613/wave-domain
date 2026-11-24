"""WeaveBridge CLI 入口

用法:
    python -m weave_bridge list          # 列出已注册子系统
    python -m weave_bridge info <text>   # 显示 WavePacket 信息
    python -m weave_bridge demo          # 跑端到端示例
    python -m weave_bridge bench         # 跑性能基准
    python -m weave_bridge test          # 跑单元测试
    python -m weave_bridge version       # 显示版本
"""
import sys
import argparse
import numpy as np


def cmd_list(args):
    """列出已注册子系统"""
    from weave_bridge import registry
    print("已注册子系统:")
    for name in registry.list():
        entry = registry.get(name)
        print(f"  - {name:30s} v{entry.version}")


def cmd_info(args):
    """显示 WavePacket 信息"""
    from weave_bridge import embed, entropy
    text = " ".join(args.text) if args.text else "default"
    wp = embed(text, dim=16)
    print(f"输入: '{text}'")
    print(f"WavePacket:")
    print(f"  origin:  {wp.origin}")
    print(f"  domain:  {wp.domain}")
    print(f"  shape:   {wp.psi.shape}")
    print(f"  norm:    {wp.norm:.6f}")
    print(f"  entropy: {entropy(wp):.6f}")
    print(f"  frequency: {wp.frequency}")
    print(f"  phase:   {wp.phase}")


def cmd_demo(args):
    """跑端到端示例"""
    import subprocess
    script = "examples/weaving_e2e.py"
    r = subprocess.run([sys.executable, "-X", "utf8", script], cwd=".")
    sys.exit(r.returncode)


def cmd_bench(args):
    """跑性能基准"""
    import subprocess
    script = "benchmarks/benchmark_p5.py"
    r = subprocess.run([sys.executable, "-X", "utf8", script], cwd=".")
    sys.exit(r.returncode)


def cmd_test(args):
    """跑单元测试"""
    import subprocess
    r = subprocess.run([sys.executable, "-m", "pytest", "tests_weaving/", "-v", "--tb=short"], cwd=".")
    sys.exit(r.returncode)


def cmd_version(args):
    """显示版本"""
    from weave_bridge import __version__, __codename__
    print(f"WeaveBridge v{__version__} ({__codename__})")


def main():
    parser = argparse.ArgumentParser(
        prog="weave_bridge",
        description="WeaveBridge — 跨子系统波域统一桥接层",
    )
    sub = parser.add_subparsers(dest="command", help="子命令")

    # list
    p_list = sub.add_parser("list", help="列出已注册子系统")
    p_list.set_defaults(func=cmd_list)

    # info
    p_info = sub.add_parser("info", help="显示 WavePacket 信息")
    p_info.add_argument("text", nargs="*", help="输入文本")
    p_info.set_defaults(func=cmd_info)

    # demo
    p_demo = sub.add_parser("demo", help="跑端到端示例")
    p_demo.set_defaults(func=cmd_demo)

    # bench
    p_bench = sub.add_parser("bench", help="跑性能基准")
    p_bench.set_defaults(func=cmd_bench)

    # test
    p_test = sub.add_parser("test", help="跑单元测试")
    p_test.set_defaults(func=cmd_test)

    # version
    p_ver = sub.add_parser("version", help="显示版本")
    p_ver.set_defaults(func=cmd_version)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
