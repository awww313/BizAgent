"""
第二阶段+第三阶段核心：三层 Prompt + JSON 约束 + Function Calling
==============================================================
BizAgent 整合了：
  1. 系统级 Prompt（角色定义）
  2. 任务级 Prompt（按任务类型切换 schema）
  3. 用户级 Prompt（动态拼接输入）
  4. Function Calling（模型 → 调用 Mock API → 格式化回复）
  + DeepSeek JSON mode 强制输出 JSON
  + 后端 JSON 解析与校验
  + 异常处理（非 JSON 输出捕获并重试）
"""

import json
import re
import inspect
import logging
import time
from dataclasses import asdict
from threading import Lock
from typing import Optional

import requests

from .prompts import BIZ_SYSTEM_PROMPT, TASK_PROMPTS
from .mock_enterprise_api import TOOL_DEFINITIONS, FUNCTION_MAP, WRITE_FUNCTIONS, INVENTORY_DB, FINANCIAL_DB, SALES_DB, EMPLOYEES_DB, CUSTOMERS_DB
from .context_manager import ContextManager, count_messages_tokens
from .task_tracker import TaskTracker
from .session_store import store as session_store
from .intent_engine import IntentEngine, IntentResult
from .analysis_ops import auto_analyze, financial_mom, financial_summary, sales_product_comparison, sales_monthly_trend, inventory_status_analysis
from .visualizer import auto_chart, line_chart, bar_chart, pie_chart, clean_old_charts
from .reflection import ReflectionPipeline, ConfidenceLevel, get_confidence_level
from .response_builder import build_clarifying_response, attach_confidence_warning
from .superstore_api import SUPERSTORE_TOOL_DEFINITIONS, SUPERSTORE_FUNCTION_MAP
from .superstore_analysis import auto_analyze_superstore
from .superstore_loader import seed_superstore
from .superstore_query import QueryScopeError, SuperstoreQuery, execute_query, resolve_query
from .exceptions import (
    AgentError,
    ModelCallError,
    TimeoutError,
    AuthError,
    RateLimitError,
    FileParseError,
    DataNotFoundError,
    retry_with_backoff,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# 有工具模式的系统 Prompt
BIZ_SYSTEM_PROMPT_WITH_TOOLS = BIZ_SYSTEM_PROMPT + """

## Function Calling 能力
你可以调用企业内部数据接口来获取实时数据：
- query_inventory: 查询产品库存
- get_financial_report: 获取财务报表
- get_sales_summary: 获取销售汇总

当用户的问题涉及具体业务数据时，优先调用对应接口获取真实数据，不要编造。
获取到数据后，用自然语言向用户汇报结果，将数据融入叙述中。如果需要展示表格型数据，放在 details 字段中。"""


def _has_required_args(func, args: dict) -> tuple[bool, list[str]]:
    """检查参数字典是否满足函数必需的参数"""
    missing = []
    try:
        sig = inspect.signature(func)
        for name, param in sig.parameters.items():
            if param.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL):
                continue
            if param.default is inspect.Parameter.empty and name not in args:
                missing.append(name)
    except (ValueError, TypeError):
        pass  # 无法检查签名时放行
    return len(missing) == 0, missing



# 意图 → 相关分析类型映射（用于过滤图表和分析报告中的无关数据）
INTENT_ANALYSIS_MAP = {
    "库存查询": {"inventory_analysis"},
    "财务报告": {"financial_mom", "financial_summary"},
    "销售分析": {"sales_comparison", "sales_extreme", "sales_trend"},
    "综合简报": {"financial_mom", "financial_summary", "sales_comparison", "sales_extreme", "sales_trend", "inventory_analysis", "employee_headcount", "customer_tier_analysis"},
    "对比分析": {"sales_comparison", "sales_trend"},
    "数据分析": {"financial_mom", "financial_summary", "sales_comparison", "sales_extreme", "sales_trend"},
    "default": {"financial_mom", "financial_summary", "sales_comparison", "sales_extreme", "inventory_analysis"},
}


def _filter_analysis_by_intent(analysis_results: dict, intent: str) -> dict:
    """根据意图只保留相关的分析结果"""
    allowed = INTENT_ANALYSIS_MAP.get(intent, INTENT_ANALYSIS_MAP["default"])
    return {k: v for k, v in analysis_results.items() if k in allowed}


# API 调用结果过滤（防止非相关数据泄露到 LLM prompt）
INTENT_API_MAP = {
    "库存查询": {"query_inventory"},
    "财务报告": {"get_financial_report"},
    "销售分析": {"get_sales_summary"},
    "综合简报": {"query_inventory", "get_financial_report", "get_sales_summary"},
    "对比分析": {"get_sales_summary"},
    "数据分析": {"get_financial_report", "get_sales_summary"},
}


def _filter_api_by_intent(api_results: dict, intent: str) -> dict:
    """根据意图只保留相关的 API 返回数据"""
    allowed = INTENT_API_MAP.get(intent, set(api_results.keys()))
    return {k: v for k, v in api_results.items() if k in allowed}


class BizAgent:
    """商务智能 Agent：三层 Prompt + 结构化 JSON 输出 + Function Calling"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "deepseek-chat",
        task_type: str = "default",
        max_retries: int = 2,
        tools: list = None,
        session_id: str = None,
        enable_tracking: bool = True,
        enable_persistence: bool = False,
        role: str = "admin",
        data_source: str = "superstore",
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.task_type = task_type
        self.max_retries = max_retries
        self.data_source = data_source
        self.all_tools = self._resolve_tools(tools or TOOL_DEFINITIONS)
        self.session_id = session_id
        self._enable_tracking = enable_tracking
        self._enable_persistence = enable_persistence
        self._tracker: Optional[TaskTracker] = None
        self._intent_engine = IntentEngine()
        self.role = role
        self._query_lock = Lock()
        self._query_scope: SuperstoreQuery | None = None
        self._query_scope_loaded = False

    def _resolve_tools(self, default_tools: list) -> list:
        """根据 data_source 选择工具集"""
        if self.data_source == "superstore":
            return SUPERSTORE_TOOL_DEFINITIONS
        return default_tools

    def _get_tools_for_role(self) -> list:
        """根据当前角色返回可用的工具列表。员工端仅暴露读操作工具。"""
        if self.role == "employee":
            return [t for t in (self.all_tools or [])
                    if t.get("function", {}).get("name") not in WRITE_FUNCTIONS]
        return self.all_tools

    @property
    def tools(self) -> list:
        """向后兼容：返回当前角色可见的工具列表"""
        return self._get_tools_for_role()

    def _ensure_session(self):
        """确保 session 在持久化存储中存在"""
        if self._enable_persistence:
            if not self.session_id:
                self.session_id = self._get_tracker().session_id
            session_store.create_session(self.session_id)

    def _get_tracker(self) -> TaskTracker:
        """获取或创建当前会话的 TaskTracker"""
        if self._tracker is None:
            self._tracker = TaskTracker.get_or_create(self.session_id)
            if self.session_id is None:
                self.session_id = self._tracker.session_id
        return self._tracker

    def _save_messages_to_store(self, messages: list, task_id: str = None):
        """批量保存消息到持久化存储"""
        if not self._enable_persistence:
            return
        try:
            session_store.save_messages(self.session_id, messages, task_id=task_id)
        except Exception as e:
            logger.warning("[Persist] 保存消息失败: %s", e)

    def _load_query_scope(self) -> SuperstoreQuery | None:
        if not self._query_scope_loaded and self._enable_persistence:
            session = session_store.get_session(self.session_id)
            try:
                metadata = json.loads(session["metadata"] or "{}") if session else {}
                scope = metadata.get("superstore_query")
                if scope:
                    self._query_scope = SuperstoreQuery(**scope)
            except (AttributeError, TypeError, ValueError):
                logger.warning("[Superstore] 无法读取已保存的查询条件")
        self._query_scope_loaded = True
        return self._query_scope

    def _save_query_scope(self, scope: SuperstoreQuery | None) -> None:
        self._query_scope = scope
        self._query_scope_loaded = True
        if self._enable_persistence:
            session_store.update_session_metadata(
                self.session_id, {"superstore_query": asdict(scope) if scope else None}
            )

    def _try_superstore_query(
        self, user_input: str, mode: str, generate_chart: bool = False
    ) -> dict | None:
        if self.data_source != "superstore":
            return None
        start = time.perf_counter()
        with self._query_lock:
            previous = self._load_query_scope()
            try:
                scope = resolve_query(user_input, previous)
            except ValueError as err:
                answer = str(err) if isinstance(err, QueryScopeError) else "无法识别日期范围，请检查年份、月份或日期。"
                result = {"status": "success", "data": {"answer": answer, "query_status": "needs_clarification"}}
            else:
                if scope is None:
                    if previous is not None:
                        self._save_query_scope(None)
                    return None
                try:
                    result = execute_query(scope, generate_chart)
                except DataNotFoundError as err:
                    result = {"status": "success", "data": {"answer": str(err), "query_status": "unavailable"}}
                else:
                    self._save_query_scope(scope)

            answer = result["data"]["answer"]
            query_status = result["data"]["query_status"]
            self._save_messages_to_store([
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
            ])
            if self._enable_persistence:
                session_store.save_eval_log(
                    session_id=self.session_id, mode=mode, user_input=user_input[:200],
                    intent="superstore_scoped_query",
                    latency_ms=int((time.perf_counter() - start) * 1000),
                    status="success" if query_status == "complete" else query_status,
                    model_response=answer[:500],
                )
            return result

    def _build_data_context(self) -> str:
        """构建企业数据上下文，注入到系统 Prompt 中"""
        lines = ["\n## 企业数据（可直接用于回答）"]

        lines.append("\n### 库存数据")
        for pid, info in INVENTORY_DB.items():
            lines.append(f"- {info['product']}：库存 {info['stock']} {info['unit']}，位于 {info['warehouse']}")

        lines.append("\n### 财务数据")
        for month, info in FINANCIAL_DB.items():
            lines.append(f"- {month}：营收 {info['revenue']:,} 元，成本 {info['cost']:,} 元，利润 {info['profit']:,} 元，利润率 {info['margin']*100:.1f}%")

        lines.append("\n### 销售数据")
        for pid, sales in SALES_DB.items():
            details = "，".join([f"{m}: {v} 件" for m, v in sales.items() if m != "total"])
            lines.append(f"- {pid}：{details}，合计 {sales['total']} 件")

        lines.append("\n### 员工信息（仅在职，status=1）")
        dept_order = {}
        for emp in EMPLOYEES_DB.values():
            if emp.get("status") == 0:
                continue
            dept = emp["department"]
            if dept not in dept_order:
                dept_order[dept] = []
            dept_order[dept].append(emp)
        for dept, members in sorted(dept_order.items()):
            names = "、".join([f"{m['name']}({m['position']})" for m in members])
            lines.append(f"- {dept}（{len(members)}人）：{names}")

        lines.append("\n### 客户信息")
        for tier in ("VIP", "企业", "普通"):
            tier_clients = [c for c in CUSTOMERS_DB.values() if c["tier"] == tier]
            if tier_clients:
                names = "、".join([c["name"] for c in tier_clients])
                total = sum(c["total_spent"] for c in tier_clients)
                lines.append(f"- {tier}客户（{len(tier_clients)}家，累计消费 {total:,} 元）：{names}")

        return "\n".join(lines)

    def _build_messages(self, user_input: str) -> list:
        """构建三层 Prompt 消息"""
        data_context = self._build_data_context()
        system_prompt = BIZ_SYSTEM_PROMPT + data_context
        task_prompt = TASK_PROMPTS.get(self.task_type, TASK_PROMPTS["default"])
        user_prompt = f"【任务要求】\n{task_prompt}\n\n【用户输入】\n{user_input}"

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _call_api(self, messages: list, use_json_mode: bool = True, tools: list = None, max_tokens: int = 1024) -> dict:
        """调用大模型 API，含分级异常处理和追踪"""
        tracker = self._get_tracker() if self._enable_tracking else None
        step_id = None

        if tracker:
            content_summary = f"model={self.model}, messages={len(messages)}, tools={bool(tools)}, json_mode={use_json_mode}"
            step_id = tracker.start_step("api_call", content_summary)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }
        if use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )

            if response.status_code == 401:
                raise AuthError(detail="API Key 无效或未配置")
            if response.status_code == 429:
                raise RateLimitError(detail=f"请求被限流: {response.text[:200]}")
            if response.status_code == 503:
                raise TimeoutError(detail="模型服务暂不可用")

            response.raise_for_status()
            result = response.json()

            if tracker and step_id:
                usage = result.get("usage", {})
                tracker.end_step("success",
                    f"tokens: {usage.get('total_tokens', '?')} "
                    f"(prompt={usage.get('prompt_tokens', '?')}, "
                    f"completion={usage.get('completion_tokens', '?')})"
                )
            return result

        except requests.exceptions.Timeout:
            if tracker and step_id:
                tracker.end_step("failed", "请求超时")
            raise TimeoutError(detail=f"请求超时 (60s)")
        except requests.exceptions.ConnectionError:
            if tracker and step_id:
                tracker.end_step("failed", "网络连接失败")
            raise ModelCallError(detail=f"无法连接到 {self.base_url}，请检查网络")
        except requests.exceptions.HTTPError as e:
            if tracker and step_id:
                tracker.end_step("failed", f"HTTP {e.response.status_code}")
            raise ModelCallError(detail=f"HTTP {e.response.status_code}: {e.response.text[:200]}")
        except (AgentError, requests.RequestException) as e:
            if tracker and step_id:
                tracker.end_step("failed", str(e)[:200])
            raise ModelCallError(detail=str(e)[:300])
        except Exception as e:
            if tracker and step_id:
                tracker.end_step("failed", str(e)[:200])
            logger.error("[API] 未预期的异常: %s", e, exc_info=True)
            raise ModelCallError(detail=f"未预期错误: {str(e)[:200]}")

    def _validate_json(self, raw: str) -> dict:
        """解析并校验 JSON（兼容 DeepSeek 末尾多余 } 的情况）"""
        if not raw:
            raise ValueError("空响应")

        code_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
        if code_match:
            raw = code_match.group(1).strip()

        raw = raw.strip()

        # DeepSeek JSON mode 偶尔会在末尾追加多余的 }
        for _ in range(5):
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError(f"返回不是 JSON 对象: {type(parsed)}")
                if "status" not in parsed:
                    parsed["status"] = "success"
                return parsed
            except json.JSONDecodeError as e:
                # 只有错误在末尾时才尝试移除多余的 }
                if raw.endswith("}") and e.pos >= len(raw) - 2:
                    raw = raw[:-1]  # 每次只移除一个字符
                else:
                    raise

        # 最后一次尝试
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"返回不是 JSON 对象: {type(parsed)}")
        if "status" not in parsed:
            parsed["status"] = "success"
        return parsed

    def chat(self, user_input: str) -> dict:
        """
        普通对话：三层 Prompt + JSON 约束，不含 Function Calling。

        返回格式: {"status": "success"|"error", "data": {...}, "error": "..."}
        """
        self._ensure_session()
        messages = self._build_messages(user_input)
        logger.info("[BizAgent] chat: task_type=%s, input=%s...", self.task_type, user_input[:50])

        # 任务追踪
        tracker = self._get_tracker() if self._enable_tracking else None
        task_id = None
        if tracker:
            task_id = tracker.start_task(user_input[:200], mode="single")
            tracker.start_step("thought", f"开始处理 {self.task_type} 类型的请求")

        last_error = None
        for attempt in range(1 + self.max_retries):
            try:
                raw_resp = self._call_api(messages)
                raw_content = raw_resp["choices"][0]["message"]["content"]

                if tracker:
                    status = "success" if attempt == 0 else f"retry#{attempt}"
                    tracker.start_step("validate", f"JSON 校验 (attempt {attempt + 1})")

                result = self._validate_json(raw_content)

                if tracker:
                    tracker.end_step("success", "JSON 校验通过")
                    # 保存最终结果
                    if task_id:
                        tracker.end_task("success", str(result)[:200])
                        self._save_messages_to_store([
                            {"role": "user", "content": user_input},
                            {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
                        ], task_id)

                return result

            except json.JSONDecodeError as e:
                last_error = "系统处理异常，请稍后重试。"
                logger.warning("[BizAgent] %s", last_error)
                if tracker:
                    tracker.start_step("retry", f"JSON 解析失败 (attempt {attempt + 1})，重试")
                messages.append({"role": "assistant", "content": raw_content})
                messages.append({
                    "role": "user",
                    "content": "输出不是合法的 JSON。请只输出合法的 JSON 对象，不要包含任何其他文字。",
                })

            except (requests.RequestException, KeyError, ModelCallError) as e:
                last_error = "系统处理异常，请稍后重试。"
                logger.error("[BizAgent] %s", last_error)
                break

            except ValueError as e:
                last_error = "系统处理异常，请稍后重试。"
                logger.warning("[BizAgent] %s", last_error)

        if tracker and task_id:
            tracker.end_task("failed", last_error)
            self._save_messages_to_store([
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": json.dumps({"status": "error", "error": last_error}, ensure_ascii=False)},
            ], task_id)
        return {"status": "error", "error": "系统处理异常，请稍后重试。", "data": None}

    def chat_stream(self, topic: str) -> dict:
        """便捷方法：自动推断任务类型后调用 chat()"""
        topic_lower = topic.lower()
        if any(kw in topic_lower for kw in ["简报", "汇报", "周报", "月报"]):
            self.task_type = "简报"
        elif any(kw in topic_lower for kw in ["销售", "营收", " revenue", "sales"]):
            self.task_type = "销售分析"
        elif any(kw in topic_lower for kw in ["数据", "分析", "指标", "趋势"]):
            self.task_type = "数据分析"
        else:
            self.task_type = "default"

        return self.chat(topic)

    # ============================================================
    # Function Calling 核心逻辑
    # ============================================================

    def _check_write_permission(self, func_name: str) -> bool:
        """检查当前角色是否有权限执行写操作"""
        if func_name in WRITE_FUNCTIONS and self.role == "employee":
            logger.warning("[Permission] 员工端尝试写操作 '%s' 被拦截", func_name)
            return False
        return True

    @staticmethod
    def _clean_response_text(text: str) -> str:
        """清除 LLM 回复中的函数调用标记等非自然语言内容"""
        if not text:
            return text
        # 移除 <tool_calls>...</tool_calls> XML 块
        text = re.sub(r'<tool_calls>.*?</tool_calls>', '', text, flags=re.DOTALL)
        # 移除 ```xml...``` 中的工具调用标记
        text = re.sub(r'```(?:xml)?\s*<invoke\s+name=.*?```', '', text, flags=re.DOTALL)
        return text.strip()

    def _execute_tool(self, tool_call: dict) -> str:
        """执行单个工具调用，返回 JSON 字符串结果"""
        func_name = tool_call["function"]["name"]
        func_args = json.loads(tool_call["function"]["arguments"])

        if not self._check_write_permission(func_name):
            return json.dumps({
                "status": "error",
                "data": {"note": "您暂无该权限。员工端仅支持数据查询，如需增删改请切换至管理端。"},
            }, ensure_ascii=False)

        func = FUNCTION_MAP.get(func_name) or SUPERSTORE_FUNCTION_MAP.get(func_name)
        if not func:
            return json.dumps({"error": f"未知工具: {func_name}"}, ensure_ascii=False)

        logger.info(f"[FunctionCall] -> {func_name}({func_args})")
        result = func(**func_args)
        result_str = json.dumps(result, ensure_ascii=False)
        logger.info(f"[FunctionCall] <- {result_str[:200]}")
        return result_str

    def _summarize_tool_results(self, tool_results: list[dict]) -> str:
        """将工具调用结果快速格式化为简短的自然语言回复，避免第二次 API 调用。"""
        parts = []
        for tr in tool_results:
            data = tr.get("data", {})
            func_name = tr.get("_func_name", "")
            # superstore_by_category
            if "categories" in data and data["categories"] and isinstance(data["categories"][0], dict):
                cats = data["categories"]
                rows = [f"{c['category']}: {c['total_sales']:.1f} 美元（利润 {c['total_profit']:.1f}）" for c in cats[:5]]
                parts.append("各品类销售情况：\n" + "\n".join(rows))
            # superstore_by_subcategory
            if "subcategories" in data:
                subs = data["subcategories"]
                rows = [f"{s['sub_category']}: {s['total_sales']:.1f} 美元（利润率 {s.get('avg_margin_pct', 0):.1f}%）" for s in subs[:8]]
                parts.append("子类别明细：\n" + "\n".join(rows))
            # superstore_by_region
            if "regions" in data and data["regions"] and isinstance(data["regions"][0], dict):
                regs = data["regions"]
                rows = [f"{r['region']}: {r['total_sales']:.1f} 美元" for r in regs[:5]]
                parts.append("各区域销售情况：\n" + "\n".join(rows))
            # superstore_by_segment
            if "segments" in data:
                segs = data["segments"]
                rows = [f"{s['segment']}: {s['total_sales']:.1f} 美元（利润 {s['total_profit']:.1f}）" for s in segs[:4]]
                parts.append("客户群销售情况：\n" + "\n".join(rows))
            # superstore_monthly_trend
            if "trends" in data:
                trends = data["trends"]
                if trends:
                    first, last = trends[0], trends[-1]
                    parts.append(f"销售趋势：{first['month']} 至 {last['month']}，销售额 {last['total_sales']:.1f} 美元")
            # superstore_top_products / loss_products
            for key in ("top_products", "loss_products"):
                if key in data:
                    items = data[key]
                    label = "畅销产品" if key == "top_products" else "亏损产品"
                    rows = [f"{i.get('product_name','?')[:20]}: {i.get('total_sales',0):.1f} 美元（利润 {i.get('total_profit',0):.1f}）" for i in items[:5]]
                    parts.append(f"{label}排名：\n" + "\n".join(rows))
            # superstore_overview
            rate_key = "margin_pct" if "margin_pct" in data else "avg_margin_pct" if "avg_margin_pct" in data else "avg_margin"
            for key in ("total_sales", "total_profit", rate_key, "line_count", "total_orders", "total_customers"):
                if key in data:
                    v = data[key]
                    label_map = {"total_sales": "总销售额", "total_profit": "总利润", "margin_pct": "利润率（总利润÷总销售额）", "avg_margin_pct": "明细平均利润率", "avg_margin": "平均利润率", "line_count": "明细条数", "total_orders": "订单总数", "total_customers": "客户总数"}
                    label = label_map[key]
                    if v is not None and key in ("margin_pct", "avg_margin_pct"):
                        v = f"{v}%"
                    parts.append(f"{label}：{v}")
            # superstore_by_state
            if "states" in data:
                states = data["states"]
                rows = [f"{s['state']}: {s['total_sales']:.1f} 美元" for s in states[:5]]
                parts.append("各州销售情况：\n" + "\n".join(rows))

        if not parts:
            return None  # 无法生成摘要，回退到模型调用

        return "；".join(parts[:6])  # 限制信息量，保持简短

    def chat_with_tools(self, user_input: str) -> dict:
        """
        Function Calling 对话：模型自动判断需要调用的企业 API，
        执行后返回结构化 JSON 结果。

        完整链路：
          用户请求 → 模型识别函数 → 调 Mock API → 模型格式化回复
        """
        self._ensure_session()
        data_context = self._build_data_context()
        messages = [
            {"role": "system", "content": BIZ_SYSTEM_PROMPT_WITH_TOOLS + data_context},
            {"role": "user", "content": user_input},
        ]

        logger.info("[BizAgent] chat_with_tools: input=%s...", user_input[:60])

        # 任务追踪
        tracker = self._get_tracker() if self._enable_tracking else None
        task_id = None
        if tracker:
            task_id = tracker.start_task(user_input[:200], mode="tools")

        try:
            # Step 1: 第一次调用，带工具定义
            if tracker:
                tracker.start_step("thought", "模型识别意图并判断是否需要调用工具")

            resp1 = self._call_api(messages, use_json_mode=False, tools=self.tools)
            msg1 = resp1["choices"][0]["message"]

            # 检查是否有 tool_calls
            if not msg1.get("tool_calls"):
                logger.info("[FunctionCall] 模型直接回复，无需调用工具")
                if tracker:
                    tracker.start_step("observation", "模型直接回答了问题，未调用工具")
                content = msg1.get("content", "")
                try:
                    result = self._validate_json(content)
                    if tracker:
                        tracker.end_step("success", "JSON 校验通过")
                        tracker.end_task("success", str(result)[:200])
                        self._save_messages_to_store([
                            {"role": "user", "content": user_input},
                            {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
                        ], task_id)
                    return result
                except (json.JSONDecodeError, ValueError):
                    result = {"status": "success", "data": {"answer": content}}
                    if tracker:
                        tracker.end_task("success", str(result)[:200])
                        self._save_messages_to_store([
                            {"role": "user", "content": user_input},
                            {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
                        ], task_id)
                    return result

            # Step 2: 执行工具调用
            tool_call = msg1["tool_calls"][0]
            func_name = tool_call["function"]["name"]

            if tracker:
                tracker.start_step("tool_call", f"调用 {func_name}({tool_call['function']['arguments']})")

            tool_result = self._execute_tool(tool_call)

            if tracker:
                tracker.end_step("success", f"{func_name} 返回: {tool_result[:200]}")

            messages.append(msg1)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": tool_result,
            })

            # Step 3: 第二次调用，让模型基于工具结果生成 JSON 回复
            if tracker:
                tracker.start_step("thought", "基于工具返回结果生成最终回复")

            resp2 = self._call_api(messages, use_json_mode=False)
            final_content = resp2["choices"][0]["message"]["content"]
            final_content = self._clean_response_text(final_content)
            logger.info("[FunctionCall] 最终回复: %s", final_content[:200])

            try:
                result = self._validate_json(final_content)
            except (json.JSONDecodeError, ValueError):
                result = {"status": "success", "data": {"answer": final_content}}

            if tracker:
                tracker.end_task("success", str(result)[:200])
                self._save_messages_to_store([
                    {"role": "user", "content": user_input},
                    {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
                ], task_id)

            return result

        except (requests.RequestException, KeyError, json.JSONDecodeError, ModelCallError) as e:
            err_msg = str(e)[:200]
            logger.error("[BizAgent] chat_with_tools 失败: %s", err_msg)
            if not isinstance(e, AgentError):
                err_msg = "系统处理异常，请稍后重试。"
            if tracker and task_id:
                tracker.end_task("failed", err_msg)
                self._save_messages_to_store([
                    {"role": "user", "content": user_input},
                    {"role": "assistant", "content": json.dumps({"status": "error", "error": err_msg}, ensure_ascii=False)},
                ], task_id)
            return {"status": "error", "error": err_msg, "data": None}

    # ============================================================
    # 快速对话：纯自然语言问答，无工具调用，无图表
    # ============================================================

    def chat_quick(self, user_input: str) -> dict:
        """
        快速对话：
          - 含 Function Calling，可查询企业数据库
          - 多轮上下文管理（summary 策略）
          - 快速响应，适合日常简单查询
        """
        self._ensure_session()
        scoped_result = self._try_superstore_query(user_input, "quick")
        if scoped_result is not None:
            return scoped_result

        # 懒初始化 ContextManager
        if not hasattr(self, "_quick_ctx") or self._quick_ctx is None:
            if self.data_source == "superstore":
                quick_system = (
                    "你是「智友」，一个专业的商务智能助手。\n\n"
                    "当前数据源为 Superstore Sales 数据集（美国零售超市 2014-2017 年交易数据），\n"
                    "涵盖 Furniture / Office Supplies / Technology 三大品类，\n"
                    "East / West / Central / South 四个区域，Consumer / Corporate / Home Office 三类客户群。\n\n"
                    "## 规则\n"
                    "1. 用纯中文自然语言回答，语言简洁清晰。\n"
                    "2. 你可以调用数据接口查询各类别、区域、客户群的销售额、利润、销量等数据。\n"
                    "3. 根据查询到的真实数据回答用户问题，数据如有不确定，明确说明。\n"
                    "4. 禁止使用 Markdown 标记（如 **、*、# 等），不要包含技术性描述。\n"
            "金额单位为美元。avg_margin_pct 是明细利润率的算术平均值，"
            "margin_pct 才是总利润除以总销售额。总利润为正时不能称该区域整体亏损。\n"
                    "5. 不要使用表情符号。\n"
                    "6. 回答应简短直接，适合快速阅读。"
                )
            else:
                quick_system = (
                    "你是「智友」，一个专业的商务智能助手。\n\n"
                    "## 规则\n"
                    "1. 用纯中文自然语言回答，语言简洁清晰。\n"
                    "2. 你可以调用企业数据接口查询库存、财务、销售、员工等信息。\n"
                    "3. 根据查询到的真实数据回答用户问题，数据如有不确定，明确说明。\n"
                    "4. 禁止使用 Markdown 标记（如 **、*、# 等），不要包含技术性描述。\n"
                    "5. 不要使用表情符号。\n"
                    "6. 回答应简短直接，适合快速阅读。"
                )
            self._quick_ctx = ContextManager(
                strategy="summary",
                api_key=self.api_key,
                base_url=self.base_url,
                recent_turns=4,
                summary_threshold=8,
            )
            self._quick_ctx.set_system(quick_system)

        # 记录总消耗
        if not hasattr(self, "_quick_tokens"):
            self._quick_tokens = 0

        self._quick_ctx.add_user(user_input)
        context_msgs = self._quick_ctx.get_context()

        _start_time = time.perf_counter()
        _retry_count = 0
        if self.data_source == "superstore":
            _intent_tasks = self._match_superstore_intent(user_input.lower(), use_llm_fallback=True)
            _intent_apis = [t["api"] for t in _intent_tasks] if _intent_tasks else ["superstore_overview"]
        else:
            _intent_apis = []
        _intent_label = ",".join(_intent_apis) if _intent_apis else ""

        try:
            # 第一次调用，带工具定义（只需识别意图，用小限制加速）
            _retry_count = 0
            while _retry_count < 3:
                try:
                    resp = self._call_api(context_msgs, use_json_mode=False, tools=self.tools, max_tokens=256)
                    break
                except (requests.RequestException, ModelCallError) as e:
                    _retry_count += 1
                    if _retry_count >= 3:
                        raise
                    logger.warning("[Quick] 重试 #%d: %s", _retry_count, e)
                    time.sleep(0.5 * _retry_count)
            msg = resp["choices"][0]["message"]
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls")
            usage = resp.get("usage", {})
            self._quick_tokens += usage.get("total_tokens", 0)

            # 处理工具调用
            tool_results_data = []
            if tool_calls:
                assistant_msg = {"role": "assistant", "content": content or None}
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                context_msgs.append(assistant_msg)

                # 逐个执行工具并记录结果
                tool_results_data = []
                for tc in tool_calls:
                    raw_result = self._execute_tool(tc)
                    context_msgs.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": raw_result,
                    })
                    try:
                        parsed = json.loads(raw_result)
                        parsed["_func_name"] = tc["function"]["name"]
                        tool_results_data.append(parsed)
                    except json.JSONDecodeError:
                        pass

                # 尝试用摘要直接生成回复（跳过第二次 API 调用），失败则轻量回退
                summary = self._summarize_tool_results(tool_results_data)
                if summary:
                    content = summary
                else:
                    resp2 = self._call_api(context_msgs, use_json_mode=False, max_tokens=512)
                    content = resp2["choices"][0]["message"].get("content", "")

            # 清理响应中的函数调用标记等非自然语言内容
            content = self._clean_response_text(content)

            # Quick 模式幻觉检测
            _has_hallucination = False
            _hallucination_detail = None
            _reflection_score = None
            if tool_calls:
                try:
                    _api_results = {}
                    for _item in tool_results_data:
                        _copy = dict(_item)
                        _fn = _copy.pop("_func_name", "unknown")
                        _api_results[_fn] = _copy
                    _reflection = ReflectionPipeline.run(
                        intent="superstore_quick", confidence=1.0,
                        params={}, template=None,
                        api_results=_api_results,
                        llm_output={"answer": content},
                        skip_l3=False,
                        is_superstore=True,
                    )
                    if _reflection.l3 and _reflection.l3.issues:
                        _has_hallucination = True
                        _hallucination_detail = json.dumps(_reflection.l3.issues, ensure_ascii=False)[:500]
                    _reflection_score = _reflection.overall_confidence
                except Exception as e:
                    logger.warning("[Quick/Reflection] 幻觉检测失败: %s", e)

            # 记入历史
            self._quick_ctx.add_assistant(content)

            # 持久化
            self._save_messages_to_store([
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": content},
            ])

            # 评估日志
            _latency = int((time.perf_counter() - _start_time) * 1000)
            if self._enable_persistence:
                try:
                    session_store.save_eval_log(
                        session_id=self.session_id, mode="quick",
                        user_input=user_input[:200], intent=_intent_label,
                        latency_ms=_latency, retry_count=_retry_count,
                        hallucination=_has_hallucination,
                        hallucination_detail=_hallucination_detail,
                        reflection_score=_reflection_score,
                        status="success", model_response=content[:500],
                    )
                except Exception as e:
                    logger.warning("[Eval] 保存评估日志失败: %s", e)

            return {
                "status": "success",
                "data": {"answer": content},
            }

        except (requests.RequestException, ModelCallError) as e:
            err_msg = str(e)[:200]
            logger.error("[Quick] 请求失败: %s", err_msg)
            if not isinstance(e, AgentError):
                err_msg = "系统处理异常，请稍后重试。"
            # 失败时的评估日志
            _latency = int((time.perf_counter() - _start_time) * 1000)
            if self._enable_persistence:
                try:
                    session_store.save_eval_log(
                        session_id=self.session_id, mode="quick",
                        user_input=user_input[:200], intent=_intent_label,
                        latency_ms=_latency, retry_count=_retry_count,
                        status="failed", error=err_msg[:200],
                    )
                except Exception as e:
                    logger.warning("[Eval] 保存评估日志失败: %s", e)
            return {"status": "error", "error": err_msg, "data": None}

    def chat_smart(self, user_input: str) -> dict:
        """已弃用：使用 chat_quick() 或 chat_with_analysis() 替代。"""
        logger.warning("[Deprecated] chat_smart() 已弃用，使用 chat_quick()")
        return self.chat_quick(user_input)

    # ============================================================
    # 第四阶段：多轮对话 + 滑动窗口上下文管理
    # ============================================================

    def chat_multi_turn(
        self,
        user_input: str,
        context_strategy: str = "none",
        system_prompt: str = None,
        **strategy_kwargs,
    ) -> dict:
        """
        多轮对话：自动维护对话历史 + 上下文裁剪。

        Args:
            user_input: 用户输入
            context_strategy: "none" | "fixed" | "summary"
            system_prompt: 系统提示（首次调用时设置，后续复用）
            **strategy_kwargs:
                - max_turns (fixed 策略)
                - recent_turns, summary_threshold (summary 策略)

        返回: {"status": "success"|"error", "data": {...}, "stats": {...}}
        """
        self._ensure_session()

        # 懒初始化 ContextManager
        if not hasattr(self, "_ctx_mgr") or self._ctx_mgr is None:
            self._ctx_mgr = ContextManager(
                strategy=context_strategy,
                api_key=self.api_key,
                base_url=self.base_url,
                **strategy_kwargs,
            )
            self._ctx_mgr.set_system(system_prompt or BIZ_SYSTEM_PROMPT + self._build_data_context())

        # 记录总消耗统计
        if not hasattr(self, "_total_tokens_used"):
            self._total_tokens_used = 0
            self._total_calls = 0

        self._ctx_mgr.add_user(user_input)
        context_msgs = self._ctx_mgr.get_context()

        turn_number = self._total_calls + 1
        logger.info(
            "[MultiTurn] turn#%d, strategy=%s, context_msgs=%d, full_history=%d",
            turn_number,
            context_strategy,
            len(context_msgs),
            len(self._ctx_mgr.get_full_history()),
        )

        # 任务追踪
        tracker = self._get_tracker() if self._enable_tracking else None
        task_id = None
        if tracker:
            task_id = tracker.start_task(
                f"[Turn#{turn_number}] {user_input[:150]}", mode="multi"
            )

        try:
            if tracker:
                tracker.start_step("api_call",
                    f"多轮对话 turn#{turn_number}, strategy={context_strategy}")

            resp = self._call_api(context_msgs)
            raw_content = resp["choices"][0]["message"]["content"]

            if tracker:
                tracker.end_step("success", "模型响应成功")

            # 统计 token
            usage = resp.get("usage", {})
            self._total_tokens_used += usage.get("total_tokens", 0)
            self._total_calls += 1

            try:
                result = self._validate_json(raw_content)
            except (json.JSONDecodeError, ValueError):
                result = {"status": "success", "data": {"answer": raw_content}}

            # 把 assistant 回复记入历史
            self._ctx_mgr.add_assistant(raw_content)

            if tracker and task_id:
                tracker.end_task("success", str(result)[:200])
                self._save_messages_to_store(
                    [{"role": "user", "content": user_input},
                     {"role": "assistant", "content": raw_content}],
                    task_id,
                )

            return {
                "status": result.get("status", "success"),
                "data": result.get("data", result),
                "stats": self._ctx_mgr.stats(),
                "usage": {
                    "total_tokens": usage.get("total_tokens", 0),
                    "accumulated_tokens": self._total_tokens_used,
                },
            }

        except (requests.RequestException, KeyError, json.JSONDecodeError, ModelCallError) as e:
            err_msg = str(e)[:200]
            logger.error("[MultiTurn] 失败: %s", err_msg)
            if not isinstance(e, AgentError):
                err_msg = "系统处理异常，请稍后重试。"
            if tracker and task_id:
                tracker.end_task("failed", err_msg)
            return {"status": "error", "error": err_msg, "data": None}

    # ============================================================
    # 第五阶段：意图分类 + 参数提取 + 模板映射
    # ============================================================

    def chat_with_intent(self, user_input: str) -> dict:
        """
        意图驱动对话：自动识别意图 → 提取参数 → 调用 API → 模板化输出。

        完整链路:
          用户口语 → 意图分类 → 参数提取 → 模板匹配
          → 自动调用企业 API → 按模板 Schema 生成结构化 JSON

        Args:
            user_input: 用户自然语言输入

        Returns:
            {
                "status": "success"|"error",
                "data": {...},
                "intent": {...},   # 意图分析详情
                "error": "..."
            }
        """
        self._ensure_session()

        logger.info("[IntentMode] 输入: %s", user_input[:80])

        tracker = self._get_tracker() if self._enable_tracking else None
        task_id = None
        if tracker:
            task_id = tracker.start_task(user_input[:200], mode="intent")

        try:
            # ---- Step 1: 意图分析 ----
            if tracker:
                tracker.start_step("intent_analysis", "意图分类 + 参数提取")

            result = self._intent_engine.process(user_input)

            if tracker:
                tracker.end_step("success", f"意图={result.intent}, 置信度={result.confidence:.0%}, 参数={result.params}")

            if not result.is_recognized:
                # 未识别到明确意图，回退到普通 chat
                logger.info("[IntentMode] 未识别到明确意图，回退到默认模式")
                if tracker:
                    tracker.start_step("fallback", "未识别意图，回退默认模式")
                    tracker.end_step("success", "fallback to chat()")

                fallback = self.chat(user_input)
                fallback["intent"] = {
                    "recognized": False,
                    "intent": result.intent,
                    "confidence": result.confidence,
                }
                if tracker and task_id:
                    tracker.end_task("success" if fallback.get("status") == "success" else "failed", str(fallback)[:200])
                return fallback

            # ---- Step 2: 执行 API 调用 ----
            api_results = {}
            if result.api_tasks:
                if tracker:
                    tracker.start_step("api_execution", f"执行 {len(result.api_tasks)} 个 API")

                for task in result.api_tasks:
                    api_name = task["api"]
                    args = task.get("args", {})
                    func = FUNCTION_MAP.get(api_name)
                    if func:
                        ok, missing = _has_required_args(func, args)
                        if not ok:
                            logger.warning("[IntentMode] API %s 缺少参数 %s，跳过", api_name, missing)
                            api_results[api_name] = {"status": "skipped", "note": f"缺少必要参数（{'、'.join(missing)}），请补充查询条件"}
                            if tracker:
                                tracker.start_step("tool_call", f"{api_name} -> 跳过（缺 {missing}）")
                                tracker.end_step("failed", f"缺少参数: {missing}")
                            continue
                        try:
                            if not self._check_write_permission(api_name):
                                api_results[api_name] = {"status": "error", "error": "您暂无该权限。员工端仅支持数据查询，如需增删改请切换至管理端。"}
                                if tracker:
                                    tracker.start_step("tool_call", f"{api_name} -> 权限不足")
                                    tracker.end_step("failed", "员工端无写权限")
                                continue

                            if tracker:
                                tracker.start_step("tool_call", f"{api_name}({args})")
                            api_data = func(**args)
                            api_results[api_name] = api_data
                            if tracker:
                                tracker.end_step("success", str(api_data)[:200])
                        except Exception as e:
                            logger.warning("[IntentMode] API %s 调用失败: %s", api_name, e)
                            api_results[api_name] = {"status": "error", "error": str(e)}
                            if tracker:
                                tracker.end_step("failed", str(e)[:200])
                    else:
                        logger.warning("[IntentMode] 未知 API: %s", api_name)
                        api_results[api_name] = {"status": "error", "error": f"未知 API: {api_name}"}

                if tracker:
                    tracker.end_step("success", f"API 结果: {len(api_results)} 个")

            # ---- Step 3: 构建增强提示 — 注入意图分析 + API 结果 + 模板 schema ----
            if tracker:
                tracker.start_step("build_prompt", "构建增强提示词")

            enhanced_messages = self._build_intent_messages(result, api_results)

            if tracker:
                tracker.end_step("success", f"消息数={len(enhanced_messages)}")

            # ---- Step 4: 调用模型生成结构化输出 ----
            if tracker:
                tracker.start_step("api_call", f"模型生成结构化输出 (intent={result.intent})")

            raw_resp = self._call_api(enhanced_messages, use_json_mode=False)
            raw_content = raw_resp["choices"][0]["message"]["content"]

            if tracker:
                tracker.end_step("success", "模型响应成功")

            # ---- Step 5: 解析 JSON 结果 ----
            if tracker:
                tracker.start_step("validate", "JSON 校验")

            try:
                output = self._validate_json(raw_content)
            except (json.JSONDecodeError, ValueError):
                output = {"status": "success", "data": {"回答": raw_content}}

            if tracker:
                tracker.end_step("success", "JSON 校验通过")

            # 组装最终返回
            final = {
                "status": output.get("status", "success"),
                "data": output.get("data", output),
                "intent": {
                    "recognized": True,
                    "intent": result.intent,
                    "confidence": result.confidence,
                    "params": result.params,
                    "matched_keywords": result.matched_keywords,
                    "api_calls": list(api_results.keys()),
                },
            }

            if tracker and task_id:
                tracker.end_task("success", f"意图={result.intent}, 结果={str(final)[:200]}")
                self._save_messages_to_store([
                    {"role": "user", "content": user_input},
                    {"role": "assistant", "content": json.dumps(final, ensure_ascii=False)},
                ], task_id)

            return final

        except (requests.RequestException, KeyError, json.JSONDecodeError, ModelCallError) as e:
            err_msg = str(e)[:200]
            logger.error("[IntentMode] 失败: %s", err_msg)
            if not isinstance(e, AgentError):
                err_msg = "系统处理异常，请稍后重试。"
            if tracker and task_id:
                tracker.end_task("failed", err_msg)
            return {"status": "error", "error": err_msg, "data": None}

    def _build_intent_messages(self, result: IntentResult, api_results: dict) -> list:
        """
        构建意图模式的消息列表：
          system prompt + 数据上下文 + 意图分析结果 + API 返回数据 + 模板输出要求
        """
        # 基础 system prompt + 数据上下文
        data_context = self._build_data_context()

        # 增强提示：意图分析 + 模板 schema
        enhanced_prompt = self._intent_engine.build_enhanced_prompt(result)

        # 拼接 API 返回的数据（剥离内部元数据）
        api_section = ""
        if api_results:
            clean_results = {}
            for api_name, data in api_results.items():
                if isinstance(data, dict):
                    clean_results[api_name] = {k: v for k, v in data.items() if not k.startswith("_")}
                else:
                    clean_results[api_name] = data
            api_section = "\n\n【API 返回数据】\n"
            for api_name, data in clean_results.items():
                api_section += f"\n--- {api_name} ---\n"
                api_section += json.dumps(data, ensure_ascii=False, indent=2)

        # 构建完整的 user prompt
        full_prompt = (
            f"{enhanced_prompt}"
            f"{api_section}"
            f"\n\n【用户原始输入】\n{result.original_input}"
        )

        system_content = (
            BIZ_SYSTEM_PROMPT
            + data_context
            + "\n\n## 意图驱动模式\n"
            + "你正在以意图驱动模式工作。上方已给出【意图识别结果】和【API 返回数据】（如有），"
            + "请严格按照【输出格式要求】中的 schema 生成 JSON 回复。\n"
            + "所有字段名使用中文，数据要真实反映 API 返回的内容。"
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": full_prompt},
        ]

    # ============================================================
    # 第六阶段：数据分析算子 + 智能可视化
    # ============================================================

    def chat_with_analysis(self, user_input: str, generate_chart: bool = True) -> dict:
        """
        增强分析对话：意图识别 → 数据获取 → 统计分析 → 可视化 → 结构化输出。

        完整链路:
          用户口语 → 意图分类 → 调 API 取数
          → 自动计算同比/环比/占比/极值/均值
          → 自动生成折线/柱状/饼图
          → 按模板 Schema 输出结构化 JSON

        Args:
            user_input: 用户输入
            generate_chart: 是否自动生成可视化图表

        Returns:
            {
                "status": "success"|"error",
                "data": {...},        # 模板化业务数据
                "analysis": {...},     # 统计分析结果
                "charts": [...],       # 图表路径列表
                "intent": {...},       # 意图分析
                "error": "..."
            }
        """
        self._ensure_session()
        scoped_result = self._try_superstore_query(user_input, "analysis", generate_chart)
        if scoped_result is not None:
            return scoped_result
        logger.info("[AnalysisMode] 输入: %s", user_input[:80])

        return self._chat_with_superstore_analysis(
            user_input, generate_chart=generate_chart
        )

    # ============================================================
    # Superstore 专用分析管线
    # ============================================================

    def _chat_with_superstore_analysis(self, user_input: str, generate_chart: bool = True) -> dict:
        """
        Superstore 数据分析管线：关键词匹配 → 数据获取 → 统计分析 → 图表 → LLM 输出。

        与 mock 模式不同的地方：
          - 意图识别使用简单关键词规则（不需要 intent_engine 的复杂分类）
          - API 调用走 SUPERSTORE_FUNCTION_MAP
          - 分析算子走 superstore_analysis.auto_analyze_superstore
        """
        _start_time = time.perf_counter()
        tracker = self._get_tracker() if self._enable_tracking else None
        task_id = None
        if tracker:
            task_id = tracker.start_task(user_input[:200], mode="superstore_analysis")

        # 确保数据已加载
        if tracker:
            tracker.start_step("seed_data", "检查/加载 Superstore 数据")
        try:
            from .enterprise_db import db as entdb
            if not entdb.is_superstore_loaded():
                seed_superstore(entdb)
        except Exception as e:
            logger.warning("[Superstore] 数据加载失败: %s", e)
        if tracker:
            tracker.end_step("success", "数据就绪")

        # ---- Step 1: 关键词匹配 → 决定需要调用哪些 API ----
        if tracker:
            tracker.start_step("intent", "关键词匹配")
        text = user_input.lower()
        api_tasks = self._match_superstore_intent(text, use_llm_fallback=True)
        if tracker:
            tracker.end_step("success", f"匹配到 {len(api_tasks)} 个 API: {[t['api'] for t in api_tasks]}")

        # ---- Step 2: 执行 API ----
        if tracker:
            tracker.start_step("api_calls", "执行 API 查询")
        api_results = {}
        for task in api_tasks:
            api_name = task["api"]
            args = task.get("args", {})
            func = SUPERSTORE_FUNCTION_MAP.get(api_name)
            if func:
                if tracker:
                    tracker.start_step("tool_call", f"{api_name}({args})")
                try:
                    api_results[api_name] = func(**args)
                    if tracker:
                        tracker.end_step("success", str(api_results[api_name])[:200])
                except Exception as e:
                    logger.warning("[Superstore] API %s 失败: %s", api_name, e)
                    api_results[api_name] = {"status": "error", "error": str(e)}
                    if tracker:
                        tracker.end_step("failed", str(e)[:200])
        if tracker:
            tracker.end_step("success", f"获得 {len(api_results)} 个 API 结果")

        # 清理内部字段
        for api_name in list(api_results.keys()):
            if isinstance(api_results[api_name], dict):
                api_results[api_name] = {
                    k: v for k, v in api_results[api_name].items()
                    if not k.startswith("_")
                }

        # ---- Step 3: 分析 ----
        if tracker:
            tracker.start_step("analysis", "统计分析")
        analysis_results = auto_analyze_superstore(api_results)
        if tracker:
            tracker.end_step("success", f"分析项: {list(analysis_results.keys())}")

        # ---- Step 4: 图表 ----
        charts = []
        if generate_chart and analysis_results:
            if tracker:
                tracker.start_step("charts", "生成图表")
            charts = self._generate_superstore_charts(api_results, analysis_results, user_input)
            if tracker:
                tracker.end_step("success", f"生成 {len(charts)} 张图表")

        # ---- Step 5: 构建 prompt 调用模型 ----
        if tracker:
            tracker.start_step("build_prompt", "构建增强提示")

        system_hint = (
            "你是「智友」，一个专业的商务智能助手。\n\n"
            "当前数据源为 Superstore Sales 数据集（美国零售超市 2014-2017 年交易数据），\n"
            "主要维度包括：产品（Furniture / Office Supplies / Technology）、\n"
            "区域（East / West / Central / South）、客户群（Consumer / Corporate / Home Office）、\n"
            "以及州、城市、运输方式等细分。\n\n"
            "## 规则\n"
            "1. 用纯中文自然语言回答。\n"
            "2. 基于提供的 API 数据分析并回答，严禁编造数据。\n"
            "3. 回答应专业简洁，突出重点数据和结论。\n"
            "4. 禁止使用 Markdown 标记（如 **、*、# 等），不要包含技术性描述。\n"
            "5. 输出格式为 JSON：{\"status\": \"success\", \"data\": {\"answer\": \"...\", \"details\": {...}}}"
        )

        api_context = []
        for name, result in api_results.items():
            api_context.append(f"[{name}]\n{json.dumps(result, ensure_ascii=False)[:3000]}")

        analysis_context = []
        for name, result in analysis_results.items():
            analysis_context.append(f"[{name}]\n{json.dumps(result, ensure_ascii=False)[:2000]}")

        user_prompt = f"""请根据以下数据回答用户问题。

用户问题：{user_input}

API 查询结果：
{chr(10).join(api_context) if api_context else "（无 API 数据）"}

统计分析结果：
{chr(10).join(analysis_context) if analysis_context else "（无分析数据）"}

请给出包含具体数据的分析报告。"""

        messages = [
            {"role": "system", "content": system_hint},
            {"role": "user", "content": user_prompt},
        ]

        if tracker:
            tracker.end_step("success", "提示构建完成")

        # ---- Step 6: 模型调用 ----
        if tracker:
            tracker.start_step("api_call", "模型生成")
        try:
            resp = self._call_api(messages, use_json_mode=False)
            raw_content = resp["choices"][0]["message"]["content"]
            if tracker:
                tracker.end_step("success", "模型响应成功")

            try:
                output = self._validate_json(raw_content)
            except (json.JSONDecodeError, ValueError):
                output = {"status": "success", "data": {"answer": raw_content}}

        except Exception as e:
            err_msg = str(e)[:200]
            logger.error("[Superstore] 模型调用失败: %s", err_msg)
            if tracker:
                tracker.end_step("failed", err_msg)
            output = {"status": "error", "data": {"answer": "系统处理异常，请稍后重试。"}}

        # ---- 结果组装 ----
        final = {
            "status": output.get("status", "success"),
            "data": output.get("data", output),
            "analysis": analysis_results,
            "charts": charts,
            "intent": {
                "recognized": True,
                "intent": "superstore_analysis",
                "api_calls": list(api_results.keys()),
            },
        }

        if tracker and task_id:
            tracker.end_task("success", f"Superstore 分析完成，{len(charts)} 张图表")

        self._save_messages_to_store([
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": json.dumps(final, ensure_ascii=False)},
        ], task_id)

        # ---- Reflection 幻觉检测 ----
        _reflection = None
        _has_hallucination = False
        _hallucination_detail = None
        _reflection_score = None
        try:
            from .reflection import ReflectionPipeline
            _reflection = ReflectionPipeline.run(
                intent="superstore_analysis", confidence=1.0,
                params={}, template=None,
                api_results=api_results, llm_output=output, skip_l3=False,
                is_superstore=True,
            )
            if _reflection.l3 and _reflection.l3.issues:
                _has_hallucination = True
                _hallucination_detail = json.dumps(_reflection.l3.issues, ensure_ascii=False)[:500]
            _reflection_score = _reflection.overall_confidence
        except Exception as e:
            logger.warning("[Reflection] 幻觉检测失败: %s", e)

        # ---- 评估日志 ----
        if self._enable_persistence:
            try:
                _token_usage = {}
                try:
                    _token_usage = resp.get("usage", {})
                except Exception:
                    pass
                session_store.save_eval_log(
                    session_id=self.session_id, task_id=task_id, mode="analysis",
                    user_input=user_input[:200],
                    intent=",".join(list(api_results.keys())),
                    intent_confidence=_reflection_score,
                    latency_ms=int((time.perf_counter() - _start_time) * 1000),
                    retry_count=0,
                    hallucination=_has_hallucination,
                    hallucination_detail=_hallucination_detail,
                    reflection_score=_reflection_score,
                    token_usage=json.dumps(_token_usage) if _token_usage else None,
                    status=output.get("status", "success"),
                    model_response=json.dumps(output, ensure_ascii=False)[:500],
                )
            except Exception as e:
                logger.warning("[Eval] 保存评估日志失败: %s", e)

        return final

    def _llm_classify_intent(self, text: str) -> list[dict]:
        """使用 LLM 对用户输入进行意图分类（关键词匹配的泛化补充）。"""
        INTENT_DESCS = {
            "superstore_overview": "整体概况：总销售额、总利润、利润率等宏观指标",
            "superstore_by_category": "按品类分析：Technology、Furniture、Office Supplies 的销售和利润",
            "superstore_by_subcategory": "按子类别分析：各品类下的子类别表现",
            "superstore_by_region": "按区域分析：East、West、Central、South 各区域对比",
            "superstore_by_segment": "按客户群分析：Consumer、Corporate、Home Office 消费特征",
            "superstore_monthly_trend": "月度趋势：按月分析销售额和利润变化趋势",
            "superstore_top_products": "畅销产品：销售额排名前列的产品",
            "superstore_loss_products": "亏损产品：利润为负的产品",
            "superstore_by_state": "按州分布：各州的销售额分布",
            "superstore_by_ship_mode": "按配送方式分析：不同配送模式的利润贡献",
            "superstore_by_year": "按年度分析：每年的销售和利润变化",
        }
        api_lines = "\n".join(f"- {k}: {v}" for k, v in INTENT_DESCS.items())
        system_prompt = (
            f"你是一个意图分类器。根据用户的提问，从以下 API 中选择最相关的 1-3 个来回答问题：\n\n"
            f"{api_lines}\n\n"
            f"只输出 JSON 数组，例如 [\"superstore_overview\", \"superstore_by_category\"]，不要其他内容。"
        )
        try:
            resp = self._call_api(
                [{"role": "system", "content": system_prompt},
                 {"role": "user", "content": f"用户问题：{text}"}],
                use_json_mode=False, max_tokens=200,
            )
            content = resp["choices"][0]["message"]["content"].strip()
            # 提取 JSON 数组
            start = content.find("[")
            end = content.rfind("]")
            if start != -1 and end != -1:
                content = content[start:end + 1]
            api_names = json.loads(content)
            if not isinstance(api_names, list):
                return []
            tasks = []
            seen = set()
            for name in api_names:
                if name in SUPERSTORE_FUNCTION_MAP and name not in seen:
                    seen.add(name)
                    tasks.append({"api": name, "args": {}})
            if tasks:
                logger.info("[Intent] LLM 分类结果: %s", [t["api"] for t in tasks])
            return tasks
        except Exception as e:
            logger.warning("[Intent] LLM 意图分类失败: %s", e)
            return []

    def _match_superstore_intent(self, text: str, use_llm_fallback: bool = False) -> list[dict]:
        """
        通过关键词匹配决定调用哪些 Superstore API。

        use_llm_fallback=True 时，当关键词完全匹配不到则尝试 LLM 泛化分类。

        Returns:
            [{"api": "superstore_by_category", "args": {}}, ...]
        """
        intent_map = [
            # 品类 — 仅 by_category，去掉自动触发子类
            (["品类", "类别", "产品类别", "类"],
             [{"api": "superstore_by_category", "args": {}}]),
            (["category", "家具", "furniture", "办公", "technology", "办公用品"],
             [{"api": "superstore_by_category", "args": {}}]),
            # 子类 — 单独触发
            (["子类", "子类别", "subcategory", "细分"],
             [{"api": "superstore_by_subcategory", "args": {}}]),
            # 区域 — 加多字关键词避免单字误触
            (["region", "区域", "地区", "东部", "西部", "南部", "中部",
              "east", "west", "south", "central", "哪个区", "各区"],
             [{"api": "superstore_by_region", "args": {}}]),
            # 客户群
            (["segment", "客户群", "consumer", "corporate", "home office", "消费群", "企业"],
             [{"api": "superstore_by_segment", "args": {}}]),
            # 月度趋势
            (["趋势", "trend", "月度", "monthly", "每月", "月份", "哪个月",
              "增长", "下降"],
             [{"api": "superstore_monthly_trend", "args": {}}]),
            # 畅销产品
            (["top", "最好", "畅销", "排名", "领先", "前10", "前 10", "产品"],
             [{"api": "superstore_top_products", "args": {"n": 10}}]),
            # 亏损
            (["亏损", "loss", "赔钱", "负利润", "不赚钱"],
             [{"api": "superstore_loss_products", "args": {"n": 10}}]),
            # 州
            (["州", "state", "省份", "地图"],
             [{"api": "superstore_by_state", "args": {}}]),
            # 配送方式
            (["运输", "ship", "配送", "物流", "快递", "配送方式"],
             [{"api": "superstore_by_ship_mode", "args": {}}]),
            # 年度 — 去掉单字 "年"，防止误触
            (["每年", "年份", "年度", "by year"],
             [{"api": "superstore_by_year", "args": {}}]),
            # 利润 — 仅 overview，不再触发 loss_products
            (["利润", "profit", "margin", "盈利", "毛利率", "盈利能力", "赚"],
             [{"api": "superstore_overview", "args": {}}]),
            # 销售概况 — 宽泛查询保持附带品类+区域
            (["销售额", "销售", "sales", "营收", "overview", "概况", "整体", "总览"],
             [{"api": "superstore_overview", "args": {}},
              {"api": "superstore_by_category", "args": {}},
              {"api": "superstore_by_region", "args": {}}]),
        ]

        matched = set()
        tasks = []
        for keywords, apis in intent_map:
            if any(kw in text for kw in keywords):
                for api_task in apis:
                    api_name = api_task["api"]
                    if api_name not in matched:
                        matched.add(api_name)
                        tasks.append(api_task)

        # 没有任何匹配 → LLM 泛化分类或默认
        if not tasks:
            if use_llm_fallback:
                llm_tasks = self._llm_classify_intent(text)
                if llm_tasks:
                    return llm_tasks
            tasks = [
                {"api": "superstore_overview", "args": {}},
                {"api": "superstore_by_category", "args": {}},
                {"api": "superstore_by_region", "args": {}},
            ]

        return tasks

    def _generate_superstore_charts(self, api_results: dict, analysis_results: dict, user_input: str) -> list:
        """根据 Superstore 分析结果为仪表盘/报告生成图表"""
        from .visualizer import bar_chart, pie_chart, line_chart
        charts = []
        text = user_input.lower()

        try:
            # 分类饼图
            cat_data = api_results.get("superstore_by_category", {})
            cats = cat_data.get("data", {}).get("categories", [])
            if cats and any(kw in text for kw in ["类", "品类", "分布", "category", "pie"]):
                labels = [c["category"] for c in cats]
                values = [c["total_sales"] for c in cats]
                pc = pie_chart(labels, values, title="各品类销售额占比")
                if "error" not in pc:
                    charts.append(pc)

            # 区域对比柱状图
            region_data = api_results.get("superstore_by_region", {})
            regions = region_data.get("data", {}).get("regions", [])
            if regions and (any(kw in text for kw in ["区域", "地区", "region"]) or not charts):
                labels = [r["region"] for r in regions]
                values = [r["total_sales"] for r in regions]
                bc = bar_chart(labels, values, title="各区域销售额对比", y_label="销售额 ($)")
                if "error" not in bc:
                    charts.append(bc)

            # 月度趋势折线图
            trend_data = api_results.get("superstore_monthly_trend", {})
            trends = trend_data.get("data", {}).get("trends", [])
            if trends and (any(kw in text for kw in ["趋势", "月度", "增长", "trend", "monthly"]) or not charts):
                months = [t["month"] for t in trends]
                lc = line_chart(months, [
                    {"label": "销售额", "values": [t["total_sales"] for t in trends]},
                    {"label": "利润", "values": [t["total_profit"] for t in trends]},
                ], title="月度销售趋势", y_label="金额 ($)")
                if "error" not in lc:
                    charts.append(lc)

            # Segment 饼图
            seg_data = api_results.get("superstore_by_segment", {})
            segs = seg_data.get("data", {}).get("segments", [])
            if segs and any(kw in text for kw in ["segment", "客户群", "细分"]):
                labels = [s["segment"] for s in segs]
                values = [s["total_sales"] for s in segs]
                pc = pie_chart(labels, values, title="客户群销售额占比")
                if "error" not in pc:
                    charts.append(pc)

            # Top 产品柱状图
            top_data = api_results.get("superstore_top_products", {})
            products = top_data.get("data", {}).get("top_products", [])
            if products:
                labels = [p["product_name"][:12] + "..." if len(p["product_name"]) > 12 else p["product_name"] for p in products[:6]]
                values = [p["total_sales"] for p in products[:6]]
                bc = bar_chart(labels, values, title="Top 产品销售额", y_label="销售额 ($)")
                if "error" not in bc:
                    charts.append(bc)

        except Exception as e:
            logger.warning("[Superstore] 图表生成异常: %s", e)

        return charts

    def reset_conversation(self):
        """重置对话历史、追踪器和意图引擎状态"""
        with self._query_lock:
            if self._load_query_scope() is not None:
                self._save_query_scope(None)
        if hasattr(self, "_ctx_mgr") and self._ctx_mgr is not None:
            self._ctx_mgr.reset()
            self._ctx_mgr = None
        if hasattr(self, "_smart_ctx") and self._smart_ctx is not None:
            self._smart_ctx.reset()
            self._smart_ctx = None
        if self._tracker is not None:
            self._tracker.reset()
        if hasattr(self, "_intent_engine") and self._intent_engine is not None:
            self._intent_engine.clear_history()
        self._total_tokens_used = 0
        self._total_calls = 0
        if hasattr(self, "_smart_tokens"):
            self._smart_tokens = 0
            self._smart_calls = 0
