"""Check the tools without a model: python test_tools.py"""
from agent import calculate, list_notes, run_tool

assert "groceries.txt" in list_notes()
assert calculate("1250 + 980 + 1410") == "3640"
assert "Week 1" in run_tool("read_note", {"name": "groceries.txt"})
for name, args in [("read_note", {"name": "../agent.py"}), ("read_note", {"name": "/etc/passwd"}),
                   ("read_note", {"name": "../../secret.txt"}), ("read_note", {"name": "missing.txt"}),
                   ("calculate", {"expression": "__import__('os')"}), ("calculate", {"expression": "1/0"}),
                   ("delete_note", {"name": "bills.txt"})]:
    assert run_tool(name, args).startswith("Error"), (name, args)
print("All tool checks passed.")
