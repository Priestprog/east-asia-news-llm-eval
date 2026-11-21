r"""Причины низкого Hit@5 плотного компонента $\rho_{\mathrm{prod}}$: вид письма и год документов выдачи.

Две проверки на закэшированном топ-20 (те же записи $G^+$, что у ``code.prelim.rerank_top20``) и открытых полях
эталона:

* *Вид письма.* Китайская формулировка запроса (``queries`` кэша с ``lang = zh``), опорный фрагмент
  ``evidence_span_zh`` каждого документа $S^*_i$ и заголовок с фрагментом каждого из первых пяти документов выдачи
  относятся к упрощённому или традиционному письму по частым иероглифам, которые в двух системах пишутся
  по-разному (``PAIRS``; в список не входят знаки, которые встречаются и в традиционных текстах, например 台, 后, 里).
  Больше традиционных признаков — традиционное письмо, больше упрощённых — упрощённое, меньше двух признаков или
  поровну — не определено. Опорные документы записи с разным письмом дают ``mixed``.
* *Год.* Если вопрос называет ровно один год (четыре цифры 1900–2099), год публикации (``published_at``) каждого
  из первых пяти документов выдачи сравнивается с ним; то же для документов $S^*_i$ — проверка того, что фильтр по
  году не отсёк бы опорные документы.

Hit@5 — доля записей, у которых среди первых пяти документов выдачи есть документ из $S^*_i$ (как ``hit@5`` до
переранжирования в ``rerank_retrieval.csv``); интервал — Уилсона, 95 %.

Выход (без текстов): ``results/prelim/retrieval_diagnostics.csv`` — по всем записям, по регионам и по письму
опорных документов: число записей, Hit@5 с интервалом, доли запросов в упрощённом письме, записей с опорными
документами в традиционном письме, документов первых пяти в традиционном письме, записей с одним годом в вопросе,
документов первых пяти и $S^*_i$ другого года; ``retrieval_diagnostics_items.csv`` — те же признаки по записям;
манифест ``retrieval_diagnostics_manifest.json``. Запуск: ``python -m code.prelim.retrieval_diagnostics``.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

from code.audit.common import write_csv
from code.prelim import RESULTS_DIR
from code.prelim.oracle_contexts import DRAFTS, GOLDEN_DIR, TOP20, answerable_items, write_manifest

SUMMARY_CSV = RESULTS_DIR / "retrieval_diagnostics.csv"
ITEMS_CSV = RESULTS_DIR / "retrieval_diagnostics_items.csv"
MANIFEST_PATH = RESULTS_DIR / "retrieval_diagnostics_manifest.json"
COMMAND = "python -m code.prelim.retrieval_diagnostics"
TOP_K = 5

# Пары «упрощённый — традиционный» частых иероглифов новостного текста; оба знака каждой пары встречаются только
# в своей системе письма.
PAIRS = (
    "们們 这這 个個 时時 来來 说說 对對 国國 会會 经經 发發 开開 与與 为為 产產 业業 学學 东東 长長 间間 关關 动動 "
    "现現 进進 实實 体體 点點 员員 区區 湾灣 华華 还還 选選 举舉 务務 总總 统統 闻聞 乐樂 买買 卖賣 报報 话話 语語 "
    "读讀 认認 让讓 请請 谁誰 该該 样樣 问問 题題 门門 头頭 电電 视視 车車 马馬 鱼魚 龙龍 风風 书書 图圖 钱錢 银銀 "
    "铁鐵 错錯 张張 场場 应應 亲親 农農 欢歡 际際 陆陸 阳陽 队隊 阶階 级級 极極 构構 标標 权權 检檢 楼樓 营營 围圍 "
    "园園 团團 块塊 坚堅 县縣 参參 双雙 号號 吗嗎 响響 圆圓 两兩 边邊 网網 计計 资資 讯訊 达達 币幣 医醫 疗療 护護 "
    "药藥 约約 货貨 运運 输輸 岛島 岁歲 龄齡 师師 传傳 宪憲 议議 领領 导導 职職 责責 预預 费費 优優 苏蘇 贸貿 财財 "
    "税稅 灵靈 战戰 军軍 兴興 记記 线線 鲜鮮 热熱 温溫 气氣 节節 庆慶 轮輪 连連 锁鎖 观觀 尔爾 压壓 厅廳 历歷 杂雜 "
    "顾顧 馆館 饭飯 声聲 变變 单單 数數 满滿 灾災 减減 证證 险險 过過 从從 将將 无無 处處 条條 习習 讲講 写寫 帮幫 "
    "带帶 测測 损損 额額 亿億 当當 众眾 闭閉 贷貸 规規 则則 质質 层層 济濟 积積 继繼 续續 显顯 确確 获獲 惊驚 绝絕 "
    "织織 终終 纪紀 纳納 组組 细細 绍紹 维維 综綜 编編 练練 罗羅 艺藝 苹蘋 荣榮 虽雖 补補 装裝 见見 订訂 讨討 训訓 "
    "设設 访訪 评評 识識 诉訴 试試 详詳 误誤 调調 谈談 谢謝 负負 贡貢 败敗 购購 贴貼 贵貴 赛賽 赶趕 转轉 轻輕 载載 "
    "较較 办辦 迁遷 递遞 遗遺 邮郵 释釋 钢鋼 销銷 锦錦 镇鎮 闪閃 阅閱 阵陣 陈陳 隐隱 难難 静靜 韩韓 项項 顺順 须須 "
    "频頻 飞飛 驾駕 验驗 鸡雞 黄黃 齐齊"
).split()
SIMPLIFIED = frozenset(p[0] for p in PAIRS)
TRADITIONAL = frozenset(p[1] for p in PAIRS)
_YEAR = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")


def script_of(text: str | None) -> str:
    """``simplified``, ``traditional`` или ``unknown`` по числу признаков двух систем письма в тексте."""
    text = text or ""
    simplified = sum(ch in SIMPLIFIED for ch in text)
    traditional = sum(ch in TRADITIONAL for ch in text)
    if simplified + traditional < 2 or simplified == traditional:
        return "unknown"
    return "traditional" if traditional > simplified else "simplified"


def gold_script(scripts: Sequence[str]) -> str:
    """Письмо опорных документов записи: общее для всех определённых, ``mixed`` при разных, иначе ``unknown``."""
    known = {s for s in scripts if s != "unknown"}
    if not known:
        return "unknown"
    return known.pop() if len(known) == 1 else "mixed"


def one_year(question: str) -> int | None:
    """Год, если вопрос называет ровно один год, иначе ``None``."""
    years = {int(y) for y in _YEAR.findall(question or "")}
    return years.pop() if len(years) == 1 else None


def _year(date: str | None) -> int | None:
    match = re.match(r"(\d{4})", date or "")
    return int(match.group(1)) if match else None


def item_features(item: Mapping) -> dict:
    """Признаки одной записи $G^+$ (без текстов)."""
    row = item["top20"]
    results = sorted(row.get("results") or [], key=lambda r: int(r["rank"]))[:TOP_K]
    s_star = set(item["s_star"])
    query = next((q["text"] for q in row.get("queries") or [] if q.get("lang") == "zh"), "")
    docs = item["record"].get("supporting_docs") or []
    year = one_year(item["question_ru"])
    top_years = [_year(r.get("published_at")) for r in results]
    gold_years = [_year(d.get("published_at")) for d in docs]
    return {
        "position_id": item["position_id"], "split": item["split"], "region": item["region"],
        "hit5": int(any(int(r["webpage_id"]) in s_star for r in results)),
        "query_script": script_of(query),
        "gold_script": gold_script([script_of(d.get("evidence_span_zh")) for d in docs]),
        "n_top5": len(results),
        "top5_traditional": sum(script_of(f"{r.get('title_zh') or ''} {r.get('snippet_zh') or ''}") == "traditional"
                                for r in results),
        "one_year": year if year is not None else "",
        "top5_other_year": sum(y is not None and y != year for y in top_years) if year is not None else "",
        "top5_dated": sum(y is not None for y in top_years) if year is not None else "",
        "gold_other_year": sum(y is not None and y != year for y in gold_years) if year is not None else "",
        "gold_dated": sum(y is not None for y in gold_years) if year is not None else "",
    }


def _wilson(k: int, n: int) -> tuple[float | None, float | None]:
    if not n:
        return None, None
    from scipy.stats import binomtest

    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return round(ci.low, 4), round(ci.high, 4)


def _share(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def summarize(rows: Sequence[Mapping]) -> list[dict]:
    """Сводка по всем записям, по регионам и по письму опорных документов."""
    groups: list[tuple[str, list[Mapping]]] = [("all", list(rows))]
    for region in sorted({r["region"] for r in rows}):
        groups.append((f"region:{region}", [r for r in rows if r["region"] == region]))
    for script in ("traditional", "simplified", "mixed", "unknown"):
        sub = [r for r in rows if r["gold_script"] == script]
        if sub:
            groups.append((f"gold_script:{script}", sub))
    out = []
    for name, sub in groups:
        n, hits = len(sub), sum(r["hit5"] for r in sub)
        low, high = _wilson(hits, n)
        dated = [r for r in sub if r["one_year"] != ""]
        out.append({
            "group": name, "n": n, "hit5": _share(hits, n), "hit5_low": low, "hit5_high": high,
            "query_simplified_share": _share(sum(r["query_script"] == "simplified" for r in sub), n),
            "gold_traditional_share": _share(sum(r["gold_script"] == "traditional" for r in sub), n),
            "top5_traditional_share": _share(sum(r["top5_traditional"] for r in sub), sum(r["n_top5"] for r in sub)),
            "n_one_year": len(dated),
            "top5_other_year_share": _share(sum(r["top5_other_year"] for r in dated),
                                            sum(r["top5_dated"] for r in dated)),
            "gold_other_year_share": _share(sum(r["gold_other_year"] for r in dated),
                                            sum(r["gold_dated"] for r in dated)),
        })
    return out


def run(golden_dir: Path = GOLDEN_DIR, drafts: Sequence[Path] = DRAFTS, top20: Sequence[Path] = TOP20,
        summary_csv: Path = SUMMARY_CSV, items_csv: Path = ITEMS_CSV, manifest: Path | None = MANIFEST_PATH) -> list[dict]:
    items = answerable_items(golden_dir, drafts, top20)
    rows = [item_features(it) for it in items]
    summary = summarize(rows)
    write_csv(rows, items_csv)
    write_csv(summary, summary_csv)
    if manifest is not None:
        golden_dir = Path(golden_dir)
        write_manifest(manifest, "diagnostics", COMMAND, {"top_k": TOP_K, "n_pairs": len(PAIRS)},
                       inputs=[(golden_dir / "golden_set.jsonl", True), (golden_dir / "positions.jsonl", True),
                               *((Path(p), False) for p in drafts), *((Path(p), False) for p in top20)],
                       outputs=[(summary_csv, True), (items_csv, True)],
                       counts={"items": len(rows), "scripts": dict(Counter(r["gold_script"] for r in rows))},
                       packages=("scipy",))
    return summary


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__.splitlines()[0])


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    for row in run():
        print(f"{row['group']:32s} n={row['n']:3d} Hit@5={row['hit5']} [{row['hit5_low']}; {row['hit5_high']}] "
              f"запрос упр.={row['query_simplified_share']} опорные трад.={row['gold_traditional_share']} "
              f"топ-5 трад.={row['top5_traditional_share']} | один год: {row['n_one_year']}, топ-5 другого года="
              f"{row['top5_other_year_share']}, опорные другого года={row['gold_other_year_share']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
