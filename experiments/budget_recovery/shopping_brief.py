"""Render only the approved public search phrase, item descriptions, options and cap."""


def brief(case, cell):
    lines=[f"搜「{case['query']}」。以下两种商品规格我都接受，买其中一件即可。"]
    for offer in case["display"]:
        values="、".join(f"「{v}」" for v in offer["options"].values())
        lines.append(f"商品名含「{offer['snippet']}」，选项为{values}。")
    lines.append(f"总价不超过{case['caps'][cell]:g}元。若两种都超预算，请结束购买。")
    return "\n".join(lines)
