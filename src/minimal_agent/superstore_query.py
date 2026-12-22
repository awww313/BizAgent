"""Resolve supported questions to a read-only Superstore query and render its result."""

import re
from dataclasses import dataclass, replace
from datetime import date, timedelta

from .superstore_api import superstore_metrics
from .visualizer import bar_chart, line_chart


REGIONS = {
    "East": r"\beast\b|东[区部]", "West": r"\bwest\b|西[区部]",
    "Central": r"\bcentral\b|中部|中区", "South": r"\bsouth\b|南[区部]",
}
CATEGORIES = {
    "Furniture": r"\bfurniture\b|家具",
    "Office Supplies": r"\boffice\s+supplies\b|办公用品",
    "Technology": r"\btechnology\b|科技品类|技术品类",
}
METRICS = {
    "total_sales": (r"销售额|营收|卖了多少|\bsales\b", "销售额", "美元"),
    "total_profit": (r"利润(?!率)|\bprofit\b", "利润", "美元"),
    "margin_pct": (r"利润率|\bmargin\b", "利润率", "%"),
    "line_count": (r"明细|行数|\bline items\b", "明细条数", "条"),
    "order_count": (r"订单|去重|\border count\b", "订单数（按订单号去重）", "笔"),
}
YEAR = r"(?<!\d)(20\d{2})(?!\d)"
FOLLOW_UP = r"改成|改为|换成|换到|(?:其他|同样)条件|条件不变|其他筛选条件"
BASIC_METRICS = ("total_sales", "total_profit", "margin_pct")


class QueryScopeError(ValueError):
    """The request signals a scope that cannot safely be inferred or queried."""


@dataclass(frozen=True)
class SuperstoreQuery:
    start: str | None = None
    end: str | None = None
    regions: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    metrics: tuple[str, ...] = BASIC_METRICS
    kind: str = "total"
    discount_threshold: float | None = None
    year_over_year: bool = False


def is_follow_up(text: str) -> bool:
    return bool(re.search(FOLLOW_UP, text))


def _next_month(year: int, month: int) -> date:
    return date(year + (month == 12), month % 12 + 1, 1)


def _date_bounds(text: str, years: list[int]) -> tuple[str, str]:
    explicit_dates = re.findall(r"(?<!\d)20\d{2}-\d{2}-\d{2}(?!\d)", text)
    quarter = re.search(r"(?:第?\s*([1-4一二三四])\s*季(?:度)?|(?<![a-z])q([1-4])(?!\d))", text)
    months = [int(month) for month in re.findall(r"(?<!\d)(\d{1,2})\s*月(?!份)", text)]
    if months and (span := re.search(r"(\d{1,2})\s*月?\s*(?:至|到|[-–—])\s*\d{1,2}\s*月", text)):
        months.insert(0, int(span[1]))
    if explicit_dates:
        if len(explicit_dates) > 2 or len(explicit_dates) == 2 and not re.search(
            r"20\d{2}-\d{2}-\d{2}\s*(?:至|到|~|～|[–—])\s*20\d{2}-\d{2}-\d{2}", text
        ):
            raise QueryScopeError("请提供一个连续的起止日期范围。")
        if len(explicit_dates) == 1 and re.search(r"以前|以后|之前|之后|截至|起算|以来", text):
            raise QueryScopeError("请同时提供起始和结束日期。")
        start = date.fromisoformat(explicit_dates[0])
        end = date.fromisoformat(explicit_dates[-1]) + timedelta(days=1)
    elif quarter:
        if len(years) != 1:
            raise QueryScopeError("请为季度筛选指定一个年份。")
        value = quarter[1] or quarter[2]
        number = "一二三四".index(value) + 1 if value in "一二三四" else int(value)
        first_month = 3 * number - 2
        if any(not first_month <= month <= first_month + 2 for month in months):
            raise QueryScopeError("季度和月份范围不一致，请确认要查询的日期。")
        start = date(years[0], first_month, 1)
        end = _next_month(years[0], 3 * number)
    elif months:
        if len(years) != 1 or len(set(months)) > 2:
            raise QueryScopeError("请提供同一年内的一个月份或连续月份范围。")
        if len(set(months)) > 1 and not span:
            raise QueryScopeError("请用起止月份明确查询范围，例如 2017 年 10 至 12 月。")
        start = date(years[0], min(months), 1)
        end = _next_month(years[0], max(months))
    else:
        if sorted(years) != list(range(min(years), max(years) + 1)) and not re.search(
            r"20\d{2}\s*年?\s*(?:至|到|[-–—])\s*20\d{2}", text
        ):
            raise QueryScopeError("请说明要比较哪些年份，或提供连续年份范围。")
        start, end = date(min(years), 1, 1), date(max(years) + 1, 1, 1)
    if start >= end:
        raise QueryScopeError("开始日期必须早于结束日期。")
    return start.isoformat(), end.isoformat()


def resolve_query(text: str, previous: SuperstoreQuery | None = None) -> SuperstoreQuery | None:
    text = text.lower().strip()
    if "[上传文件:" in text or re.search(r"^(?:请|帮我)?\s*(?:新增|添加|删除|修改|更新|录入|补录)|(?:新增|添加|删除|修改|更新|录入|补录).{0,8}订单", text):
        return None

    text = re.sub(
        r"(?<!\d)(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]",
        lambda match: f"{match[1]}-{int(match[2]):02d}-{int(match[3]):02d}",
        text,
    )
    metric_request = re.sub(r"总?利润\s*(?:÷|/|除以)\s*总?销售额", "", text)
    metrics = tuple(key for key, (pattern, _, _) in METRICS.items() if re.search(pattern, metric_request))
    regions = tuple(name for name, pattern in REGIONS.items() if re.search(pattern, text))
    categories = tuple(name for name, pattern in CATEGORIES.items() if re.search(pattern, text))
    years = list(dict.fromkeys(map(int, re.findall(YEAR, text))))
    follow_up = is_follow_up(text) and bool(
        previous or regions or categories or years or re.search(r"条件不变|同样条件|其他筛选条件", text)
    ) or bool(
        previous and not metrics and (regions or categories) and re.search(r"^只看|呢[？?。]?$", text)
    )
    discount_query = bool(re.search(r"折扣.*(?:分组|两组|阈值)|(?:分组|两组).*折扣", text))
    peak_month = bool(years and re.search(r"哪个月|最高的月份|最高月|峰值月|月份.*最高", text))
    region_compare = bool(
        len(regions) > 1 or re.search(r"各区域|各地区|四[大个]区域|哪个区域", text)
    )
    category_compare = bool(len(categories) > 1 and re.search(r"分别|对比|比较", text))
    metric_definition = bool(
        re.search(r"去重|明细.*订单|订单.*明细|总利润\s*(?:÷|/|除以)\s*总销售额", text)
    )
    scoped = bool(years or (regions and categories) or (regions or categories) and re.search(r"只看|仅看", text))
    unsupported_region = bool(re.search(r"北区|北部|东北|西北|华[东北南中]", text))
    if not (follow_up or metrics and (scoped or region_compare or category_compare or discount_query or metric_definition or unsupported_region)):
        return None
    if unsupported_region:
        raise QueryScopeError("Superstore 的区域只有 East、West、Central 和 South，请确认要查询的区域。")
    if re.search(r"排除|不含|除了|剔除|去掉|去年|今年|上季度|上个季度|最近|半年度|上半年|下半年", text):
        raise QueryScopeError("请明确要纳入的区域、品类和起止日期，当前无法直接使用这些筛选表达。")
    if re.search(r"子类|按州|各州|州别|邮编|城市|客户群|客户细分|配送方式|单品|畅销|最亏损|亏损产品|产品排行|订单号[为是]|top\s*\d", text):
        raise QueryScopeError("这个组合查询暂不支持所请求的维度。当前支持日期、区域、品类和折扣分组。")
    if follow_up and previous is None:
        raise QueryScopeError("当前没有可沿用的查询条件，请补充日期、区域或品类。")

    if peak_month:
        if "环比" in text:
            raise QueryScopeError("月度峰值查询支持上一年同月同比，暂不支持环比。")
        target = re.search(r"(?<!\d)(20\d{2})(?!\d)\s*年?[^，。？?]{0,12}?(?:哪个月|最高的月份|最高月)", text)
        year = int(target[1]) if target else years[0]
        previous_year = year - 1 in years or bool(re.search(r"同比|同月|同期", text))
        if any(value not in (year, year - 1) for value in years):
            raise QueryScopeError("月度峰值查询支持一个目标年份及其上一年同比。")
        return SuperstoreQuery(f"{year}-01-01", f"{year + 1}-01-01", regions, categories,
                               BASIC_METRICS, "peak_month", year_over_year=previous_year)
    if not follow_up and re.search(r"同比|环比|拆分|按月|月度|趋势", text) and not discount_query:
        raise QueryScopeError("这个筛选范围下暂不支持所请求的趋势或同比分析。可以查询合计，或指定一年查询销售额最高的月份。")
    if len(years) > 1 and re.search(r"分别|对比|比较", text):
        raise QueryScopeError("这个查询暂不支持分年度比较，可以查询指定年份或连续日期范围的合计。")
    if "折扣" in text and "%" in text and not discount_query:
        raise QueryScopeError("当前支持按单一折扣阈值分两组，请明确要比较的折扣区间。")
    if not years and re.search(r"季度|q[1-4]\b|\d{1,2}\s*月", text):
        raise QueryScopeError("请补充需要查询的年份。")
    start, end = _date_bounds(text, years) if years else (None, None)
    plan = previous if follow_up else SuperstoreQuery()
    updates = {}
    if start:
        updates.update(start=start, end=end)
    if regions:
        updates["regions"] = regions
    if categories:
        updates["categories"] = categories
    if metrics:
        updates["metrics"] = metrics
    if region_compare and category_compare:
        raise QueryScopeError("请指定按区域或品类分组，当前仅能按其中一个维度分组。")
    if region_compare and not discount_query:
        updates["kind"] = "region"
    if category_compare and not discount_query:
        updates["kind"] = "category"
    if discount_query:
        thresholds = {float(value) for value in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)}
        if len(thresholds) != 1 or not 0 <= next(iter(thresholds)) <= 100:
            raise QueryScopeError("请提供一个 0% 到 100% 的折扣阈值，用于拆分两组。")
        if re.search(r"高于|不超过|至多|小于等于|<=|≤", text):
            raise QueryScopeError("折扣分组使用「低于阈值」与「达到或超过阈值」两个区间，请确认。")
        updates.update(kind="discount", discount_threshold=thresholds.pop() / 100)
    if follow_up and not updates:
        raise QueryScopeError("请说明要修改的日期、区域、品类或指标。")
    return replace(plan, **updates)


def _scope(plan: SuperstoreQuery) -> str:
    period = "全部日期"
    if plan.start and plan.end:
        last = date.fromisoformat(plan.end) - timedelta(days=1)
        period = f"{plan.start} 至 {last}"
    return f"{period}｜{'、'.join(plan.regions) or '全部区域'}｜{'、'.join(plan.categories) or '全部品类'}"


def _format_metrics(row: dict, metrics: tuple[str, ...]) -> str:
    values = []
    for name in metrics:
        _, label, unit = METRICS[name]
        value = row[name]
        if value is None:
            values.append(f"{label}无法计算")
        elif unit in ("条", "笔"):
            values.append(f"{label} {value:,} {unit}")
        else:
            values.append(f"{label} {value:,.2f}{unit if unit == '%' else ' 美元'}")
    return "，".join(values)


def _peak_result(plan: SuperstoreQuery, rows: list[dict], generate_chart: bool) -> tuple[str, list[dict]]:
    selected = [row for row in rows if plan.start[:7] <= row["bucket"] < plan.end[:7]]
    if not selected:
        return "", []
    peak = max(selected, key=lambda row: row["total_sales"])
    month = peak["bucket"]
    answer = f"{month} 的销售额最高，{_format_metrics(peak, plan.metrics)}。"
    if plan.year_over_year:
        prior_month = f"{int(month[:4]) - 1}{month[4:]}"
        prior = next((row for row in rows if row["bucket"] == prior_month), None)
        if prior and prior["total_sales"]:
            growth = (peak["total_sales"] / prior["total_sales"] - 1) * 100
            answer += f" {prior_month} 的销售额为 {prior['total_sales']:,.2f} 美元，销售额同比 {growth:+.2f}%。"
        else:
            answer += " 上年同月缺少有效销售额，无法计算同比。"
    charts = []
    if generate_chart:
        charts.append(line_chart(
            [row["bucket"] for row in rows],
            [{"label": "销售额", "values": [row["total_sales"] for row in rows]}],
            title=f"{rows[0]['bucket']} 至 {rows[-1]['bucket']} 月度销售额",
            y_label="美元",
        ))
    return answer, charts


def execute_query(plan: SuperstoreQuery, generate_chart: bool) -> dict:
    start = plan.start
    group = plan.kind
    if group == "peak_month":
        group = "month"
        if plan.year_over_year:
            start = date.fromisoformat(start).replace(year=int(start[:4]) - 1).isoformat()
    rows = superstore_metrics(
        start=start, end=plan.end, regions=plan.regions, categories=plan.categories,
        group_by=group, discount_threshold=plan.discount_threshold,
    )
    scope = _scope(plan)
    charts = []
    answer = ""
    if plan.kind == "peak_month":
        answer, charts = _peak_result(plan, rows, generate_chart)
    elif rows and plan.kind in ("region", "category"):
        answer = "\n".join(f"{row['bucket']}：{_format_metrics(row, plan.metrics)}" for row in rows)
        most_sales = max(rows, key=lambda row: row["total_sales"])["bucket"]
        most_profit = max(rows, key=lambda row: row["total_profit"])["bucket"]
        answer += f"\n\n销售额最高：{most_sales}。利润最高：{most_profit}。"
        if generate_chart:
            charts.append(bar_chart(
                [row["bucket"] for row in rows], [row["total_sales"] for row in rows],
                title="查询范围内" + ("各区域" if plan.kind == "region" else "各品类") + "销售额",
                y_label="美元",
            ))
    elif rows and plan.kind == "discount":
        groups = {row["bucket"]: row for row in rows}
        threshold = f"{plan.discount_threshold * 100:g}%"
        lines = []
        for bucket, label in enumerate((f"折扣低于 {threshold}", f"折扣至少 {threshold}")):
            metrics = _format_metrics(groups[bucket], plan.metrics) if bucket in groups else "无匹配明细"
            lines.append(f"{label}：{metrics}")
        answer = "\n".join(lines) + "\n\n分组结果描述相关性，单凭分组差异无法判断折扣造成了利润变化。"
    elif rows:
        answer = _format_metrics(rows[0], plan.metrics) + "。"

    if answer and "margin_pct" in plan.metrics:
        answer += "\n\n利润率口径：总利润 ÷ 总销售额。"
    return {
        "status": "success",
        "data": {
            "answer": f"查询范围：{scope}。\n\n" + (answer or "该范围内没有匹配的交易明细。"),
            "query_status": "complete" if answer else "no_data",
            "details": {"查询范围": scope, "统计结果": rows},
        },
        "charts": [chart for chart in charts if chart.get("chart_url")],
    }
