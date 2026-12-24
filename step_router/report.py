"""Offline report. The HTML contains no response text or request headers."""

import csv
from html import escape
from pathlib import Path
from string import Template

from .experiment import RATES, STEP, FLASH


def fmt(value, spec=""):
    return "—" if value is None else escape(format(value, spec))


def route(row):
    provider_model = row.get("provider_model", row["model"])
    title = f"第 {row['turn']} 轮 · {provider_model}"
    model_key = row.get("model_key")
    if model_key in {"step5", "step37-flash"}:
        label = "S" if model_key == "step5" else "F"
    else:
        label = "S" if row["model"] == STEP else "F"
    return f'<span class="{label}" title="{escape(title)}">{label}</span>'


def write_report(folder, meta, rows, summary):
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=["mode", *summary[0]])
        writer.writeheader()
        for item in summary:
            writer.writerow(dict(item, mode=meta["target"]))

    groups = []
    for item in summary:
        batch = [r for r in rows if r["group"] == item["group"]]
        track = "".join(route(r) for r in batch)
        rate = item["hit_rate"]
        name = item["strategy"]
        if item["group"] in "ABCDEF":
            name = item["group"] + " · " + name
        meter = "" if rate is None else f'<i style="width:{rate:.3%}"></i>'
        groups.append(f"""<tr><th>{escape(name)}</th><td><div class="track">{track}</div></td>
            <td>{item['switches']}</td><td><div class="gauge"><div>{meter}</div>
            {fmt(rate, ".1%")}</div></td><td>{fmt(item['uncached'], ",")}</td>
            <td>{fmt(item['public_cny'], ".5f")}</td>
            <td>{item['ok']}/{item['requests']}</td></tr>""")
    details = []
    for r in rows:
        values = [r["group"], r["turn"], r["model"], r.get("error") or r["reason"],
                  r["prompt"], r["cached"], r["output"], r["first_reasoning_ms"],
                  r["first_content_ms"], r["elapsed_ms"]]
        details.append("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in values) + "</tr>")
    simulation = meta["target"] == "simulation"
    mock = "mock" in meta["target"]
    status = "离线模拟" if simulation else "Mock · 非真实" if mock else "真实请求 · " + meta["target"]
    success = sum(r["ok"] for r in rows)
    attempted = meta.get("attempted", len(rows))
    failed = meta.get("failed", attempted - success)
    if meta["target"] == "import":
        status = "本地导入 · 来源未核验"
    if success < meta["planned"]:
        status += " · 未完成"
    if failed:
        status += f" · {failed} 失败"
    if simulation:
        note = "假设各模型保留上次完整输入前缀，每轮追加 32 tokens。数值来自模拟，未调用 API。"
    elif mock:
        note = "Mock 数据仅验证采集与报告管线，不代表 Step Plan、模型缓存或真实延迟。"
    elif meta["target"] == "import":
        note = "来自外部实验文件，未重新发送请求。缺失指标与未估算费用显示为横线。"
    else:
        note = "按服务返回的缓存字段汇总。缺失或失败显示为横线，未完成的运行不宜跨组比较。"
    page = Template(Path(__file__).with_name("report.html").read_text(encoding="utf-8"))
    html = page.substitute(
        mode=status, note=note, run=escape(meta["run_id"]), success=success,
        count=meta["planned"], failed=failed, rows="".join(groups), details="".join(details),
        size=meta["size_k"] or 8, s=list(RATES[STEP]), f=list(RATES[FLASH]),
    )
    (folder / "report.html").write_text(html, encoding="utf-8")
