"""CPU smoke coverage for the end-to-end user-network repair agent."""
import copy

from wmflow import llm
from wmflow.chain_repair import _parse_repair, repair_chain, validate_chain
from wmflow.recipes import hidden


def test_valid_chain_and_fenced_nested_json():
    import torch
    enc, dec, _ = hidden(msg_len=12, size=64)
    rng_before = torch.random.get_rng_state().clone()
    result = validate_chain(enc.spec, dec.spec, attack_layer="none")
    assert torch.equal(torch.random.get_rng_state(), rng_before), "smoke 不得改写训练 RNG"
    assert result["ok"], result
    assert result["decoder_output"] == [12]
    assert result["gradient"]["encoder"]["missing_or_zero_modules"] == []
    parsed = _parse_repair('''text\n```json\n{"summary":"fix", "encoder_patch":[], "decoder_patch":[{"id":"out","params":{"msg_len":12}}]}\n```''')
    assert parsed["decoder_patch"][0]["params"]["msg_len"] == 12
    print("[ok] 完整链路前向/梯度/攻击验证 + fenced JSON")


def test_repair_bad_bit_head_without_mutating_input():
    enc, dec, _ = hidden(msg_len=12, size=64)
    broken = copy.deepcopy(dec.spec)
    next(m for m in broken["modules"] if m["id"] == "out")["params"]["msg_len"] = 13
    before = copy.deepcopy(broken)
    old_call = llm.call_llm
    llm.call_llm = lambda *a, **k: "```json\n{\"summary\":\"对齐消息长度\",\"encoder_patch\":[],\"decoder_patch\":[{\"id\":\"out\",\"params\":{\"msg_len\":12}}]}\n```"
    try:
        result = repair_chain(enc.spec, broken, attack_layer="none")
    finally:
        llm.call_llm = old_call
    assert result["ok"] and result["repaired"], result
    assert result["validation"]["ok"]
    assert broken == before, "修复 Agent 不得原地改写用户结构"
    print("[ok] 错误 bit_head 自动修复且候选通过门禁/原结构不变")


if __name__ == "__main__":
    test_valid_chain_and_fenced_nested_json()
    test_repair_bad_bit_head_without_mutating_input()
    print("\nALL CHAIN REPAIR TESTS PASSED")
