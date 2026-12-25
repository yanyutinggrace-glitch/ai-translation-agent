import json
import re
import time
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
from zhipuai import ZhipuAI

# -----------------------------
# 1. 页面基本配置
# -----------------------------
st.set_page_config(
    page_title="AI笔译助教",
    page_icon="📝",
    layout="wide"
)

st.title("📝 AI笔译助教")
st.caption("英汉互译多维质量评估与自主学习系统")

# 初始化 Session State
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_used_model" not in st.session_state:
    st.session_state.last_used_model = None
if "last_fallback_note" not in st.session_state:
    st.session_state.last_fallback_note = ""
if "resolved_app_tokens" not in st.session_state:
    st.session_state.resolved_app_tokens = {}

# 与飞书多维表格完全一致的 12 列字段名
COLUMNS_ORDER = [
    "Timestamp", "Student_ID", "Direction", "Source_Text", "Target_Text",
    "Category", "Error_Code", "Error_Name", "Severity",
    "Problematic_Segment", "Reason", "Revised_Target"
]

FREE_DEFAULT_MODEL = "glm-4.7-flash"

# -----------------------------
# 2. 侧边栏配置与智能分级路由
# -----------------------------
with st.sidebar:
    st.header("🔄 翻译诊断模式")
    translation_direction = st.radio(
        "请选择当前练习的翻译方向：",
        ["汉译英 (C-E)", "英译汉 (E-C)"]
    )

    enable_philosophy_mode = False
    if translation_direction == "汉译英 (C-E)":
        enable_philosophy_mode = st.checkbox(
            "启用中国哲学典籍专项诊断",
            value=False,
            help="针对王夫之船山哲学等中国古典哲学典籍英译开启，开启后将自动调用高阶推理模型"
        )

    st.divider()
    st.header("⚙️ 模型调度设置")

    try:
        api_key = st.secrets["ZHIPU_API_KEY"]
    except Exception:
        api_key = ""

    routing_mode = st.radio(
        "调度策略",
        ["智能分级路由（推荐）", "手动指定模型"],
        index=0,
        help="智能分级：常规练习用免费模型，开启哲学典籍专项时自动切换旗舰付费模型；若遇高峰拥堵(1305)将自动切换备用模型"
    )

    if routing_mode == "智能分级路由（推荐）":
        pro_model = st.selectbox(
            "典籍专项调用的付费模型",
            ["glm-5.4", "glm-5.3-flash"],
            index=0,
            help="glm-5.4 推理与典籍义理辨析最强；glm-5.3-flash 速度更快、费用更低"
        )
        active_model = pro_model if enable_philosophy_mode else FREE_DEFAULT_MODEL
        if enable_philosophy_mode:
            st.info(f"🧠 典籍专项已开启，首选调用：**`{active_model}`**（拥堵自动容灾）")
        else:
            st.success(f"⚡ 常规练习模式，首选调用：**`{active_model}`**（拥堵自动切备用免费模型）")
    else:
        active_model = st.selectbox(
            "手动选择大模型",
            ["glm-4-flash-250414", "glm-4.7-flash", "glm-4-flash", "glm-5.4", "glm-5.3-flash"],
            index=0,
            help="前三个为免费模型（glm-4-flash-250414 并发更稳）；后两个为付费高阶模型"
        )

# -----------------------------
# 3. 飞书多维表格云端持久化模块
# -----------------------------
def get_feishu_config():
    """读取飞书配置，未配置时返回 None 避免页面崩溃"""
    try:
        cfg = {
            "app_id": str(st.secrets["FEISHU_APP_ID"]).strip(),
            "app_secret": str(st.secrets["FEISHU_APP_SECRET"]).strip(),
            "app_token": str(st.secrets["FEISHU_APP_TOKEN"]).strip(),
            "table_id": str(st.secrets["FEISHU_TABLE_ID"]).strip(),
        }
        if all(cfg.values()):
            return cfg
        return None
    except Exception:
        return None


@st.cache_data(ttl=5400, show_spinner=False)
def get_feishu_tenant_token(app_id, app_secret):
    """获取飞书 tenant_access_token（有效期2小时，缓存1.5小时）"""
    url = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
    resp = requests.post(
        url,
        json={"app_id": app_id, "app_secret": app_secret},
        timeout=10
    )
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取飞书 Token 失败 (code={data.get('code')}): {data.get('msg')}")
    return data["tenant_access_token"]


def get_effective_app_token(tenant_token, raw_token, table_id):
    """自动兼容 /base/ 与 /wiki/ 链接"""
    cache_key = f"{raw_token}:{table_id}"
    if cache_key in st.session_state.resolved_app_tokens:
        return st.session_state.resolved_app_tokens[cache_key]

    headers = {"Authorization": f"Bearer {tenant_token}"}

    test_url = (
        f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
        f"{raw_token}/tables/{table_id}/records?page_size=1"
    )
    try:
        test_resp = requests.get(test_url, headers=headers, timeout=10).json()
        if test_resp.get("code") == 0:
            st.session_state.resolved_app_tokens[cache_key] = raw_token
            return raw_token
    except Exception:
        pass

    wiki_url = f"https://open.feishu.cn/open-apis/wiki/v2/spaces/get_node?token={raw_token}"
    try:
        wiki_resp = requests.get(wiki_url, headers=headers, timeout=10).json()
        if wiki_resp.get("code") == 0:
            node = wiki_resp.get("data", {}).get("node", {})
            obj_token = node.get("obj_token")
            if node.get("obj_type") == "bitable" and obj_token:
                st.session_state.resolved_app_tokens[cache_key] = obj_token
                return obj_token
    except Exception:
        pass

    return raw_token


def _safe_str(val):
    return "" if val is None else str(val)


def _normalize_cell(val):
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts)
    return "" if val is None else str(val)


def save_log(student_id, direction, source_text, target_text, eval_data):
    """将每次诊断结果批量写入飞书多维表格"""
    cfg = get_feishu_config()
    if not cfg:
        return False, "未在 Secrets 中检测到完整的飞书配置，本次记录未同步云端。"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    errors = eval_data.get("errors", [])
    revised = _safe_str(eval_data.get("revised_translation", ""))

    feishu_records = []
    if not errors:
        feishu_records.append({
            "fields": {
                "Timestamp": timestamp,
                "Student_ID": _safe_str(student_id),
                "Direction": _safe_str(direction),
                "Source_Text": _safe_str(source_text),
                "Target_Text": _safe_str(target_text),
                "Category": "None",
                "Error_Code": "0.0",
                "Error_Name": "No Error",
                "Severity": "None",
                "Problematic_Segment": "",
                "Reason": "译文准确流畅，未检测到明显错误。",
                "Revised_Target": revised
            }
        })
    else:
        for err in errors:
            feishu_records.append({
                "fields": {
                    "Timestamp": timestamp,
                    "Student_ID": _safe_str(student_id),
                    "Direction": _safe_str(direction),
                    "Source_Text": _safe_str(source_text),
                    "Target_Text": _safe_str(target_text),
                    "Category": _safe_str(err.get("category", "")),
                    "Error_Code": _safe_str(err.get("error_code", "")),
                    "Error_Name": _safe_str(err.get("error_name", "")),
                    "Severity": _safe_str(err.get("severity", "")),
                    "Problematic_Segment": _safe_str(err.get("problematic_segment", "")),
                    "Reason": _safe_str(err.get("reason", "")),
                    "Revised_Target": revised
                }
            })

    try:
        token = get_feishu_tenant_token(cfg["app_id"], cfg["app_secret"])
        app_token = get_effective_app_token(token, cfg["app_token"], cfg["table_id"])
        url = (
            f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
            f"{app_token}/tables/{cfg['table_id']}/records/batch_create"
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8"
        }
        resp = requests.post(url, headers=headers, json={"records": feishu_records}, timeout=15)
        res_json = resp.json()
        if res_json.get("code") == 0:
            return True, f"成功同步 {len(feishu_records)} 条记录至飞书多维表格"
        return False, f"飞书写入报错 (code={res_json.get('code')}): {res_json.get('msg')}"
    except Exception as e:
        return False, f"飞书接口请求异常: {str(e)}"


def load_logs_from_feishu():
    """从飞书多维表格拉取全量归档数据"""
    cfg = get_feishu_config()
    if not cfg:
        return pd.DataFrame(columns=COLUMNS_ORDER), "尚未配置飞书 Secrets"

    try:
        token = get_feishu_tenant_token(cfg["app_id"], cfg["app_secret"])
        app_token = get_effective_app_token(token, cfg["app_token"], cfg["table_id"])
        headers = {"Authorization": f"Bearer {token}"}
        all_rows = []
        page_token = None

        while True:
            url = (
                f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
                f"{app_token}/tables/{cfg['table_id']}/records?page_size=500"
            )
            if page_token:
                url += f"&page_token={page_token}"

            resp = requests.get(url, headers=headers, timeout=15)
            res_json = resp.json()
            if res_json.get("code") != 0:
                return pd.DataFrame(columns=COLUMNS_ORDER), (
                    f"读取失败 (code={res_json.get('code')}): {res_json.get('msg')}"
                )

            data = res_json.get("data", {})
            for item in data.get("items", []):
                raw_fields = item.get("fields", {})
                row = {k: _normalize_cell(v) for k, v in raw_fields.items()}
                all_rows.append(row)

            if data.get("has_more"):
                page_token = data.get("page_token")
            else:
                break

        if not all_rows:
            return pd.DataFrame(columns=COLUMNS_ORDER), None

        df = pd.DataFrame(all_rows)
        for col in COLUMNS_ORDER:
            if col not in df.columns:
                df[col] = ""
        return df[COLUMNS_ORDER], None
    except Exception as e:
        return pd.DataFrame(columns=COLUMNS_ORDER), f"读取异常: {str(e)}"


# -----------------------------
# 4. 容灾队列、JSON 解析与幻觉过滤
# -----------------------------
def get_fallback_models(primary_model):
    """遇到 1305 高峰拥堵或 1113 余额不足时，按优先级顺次自动切换模型"""
    chains = {
        "glm-5.4": ["glm-5.4", "glm-5.3-flash", "glm-4.7-flash", "glm-4-flash-250414", "glm-4-flash"],
        "glm-5.3-flash": ["glm-5.3-flash", "glm-4.7-flash", "glm-4-flash-250414", "glm-4-flash"],
        "glm-4.7-flash": ["glm-4.7-flash", "glm-4-flash-250414", "glm-4-flash"],
        "glm-4-flash-250414": ["glm-4-flash-250414", "glm-4-flash", "glm-4.7-flash"],
        "glm-4-flash": ["glm-4-flash", "glm-4-flash-250414", "glm-4.7-flash"],
    }
    return chains.get(primary_model, [primary_model, "glm-4-flash-250414", "glm-4-flash"])


def _is_switchable_api_error(err_text):
    """判断是否属于可自动切换备用模型的错误（拥堵 1305 / 限流 429 / 余额不足 1113）"""
    keywords = ["1305", "429", "访问量过大", "请求过多", "1113", "余额不足", "无可用资源包"]
    return any(k in err_text for k in keywords)


def _parse_json_response(raw_content):
    """稳健提取模型输出的 JSON，兼容偶发 Markdown 代码块包裹"""
    text = (raw_content or "").strip()
    if not text:
        raise ValueError("模型返回正文为空")
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _call_zhipu_safely(client, model, messages, temperature):
    """调用智谱接口，并在推理模型返回空正文时自动进行兼容重试"""
    is_glm5 = model.startswith("glm-5")
    max_toks = 8192 if is_glm5 else 4096

    # 第 1 次尝试：标准 JSON 模式（glm-5 系列放宽 max_tokens 防止深度思考耗尽额度）
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_toks,
        response_format={"type": "json_object"},
    )
    choice = response.choices[0]
    raw_content = (getattr(choice.message, "content", None) or "").strip()
    finish_reason = getattr(choice, "finish_reason", None)

    if raw_content:
        return raw_content

    # 若为空且属于平台内容审核拦截，直接给出明确提示
    if finish_reason == "sensitive":
        raise RuntimeError(
            f"模型 `{model}` 返回空正文（finish_reason=sensitive），"
            "当前古籍文本可能触发了平台内容审核（如涉及“夷狄/中国”等敏感字眼），可尝试换用 glm-5.3-flash 或免费模型测试。"
        )

    # 第 2 次抢救重试：关闭深度思考并移除 response_format，规避思考耗尽或 JSON 模式冲突
    if is_glm5:
        try:
            resp_retry = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=4096,
                extra_body={"thinking": {"type": "disabled"}},
            )
        except Exception:
            resp_retry = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=4096,
            )
        choice2 = resp_retry.choices[0]
        raw_content2 = (getattr(choice2.message, "content", None) or "").strip()
        finish_reason2 = getattr(choice2, "finish_reason", None)
        if raw_content2:
            return raw_content2
        finish_reason = finish_reason2

    raise RuntimeError(
        f"模型 `{model}` 返回了空正文（finish_reason={finish_reason}），无法解析 JSON。"
    )


def filter_hallucinated_errors(errors, target_text):
    """过滤模型常见的字符级幻觉与无中生有报错"""
    cleaned = []
    for err in errors:
        code = _safe_str(err.get("error_code", "")).strip()
        seg = _safe_str(err.get("problematic_segment", "")).strip()
        reason = _safe_str(err.get("reason", "")).strip()

        if code == "3.1" and seg:
            if ("missing space" in reason.lower() or "缺少空格" in reason) and " " in seg:
                continue

        if code != "1.2" and seg:
            trimmed_seg = seg.strip("'\"`“”‘’")
            if seg not in target_text and trimmed_seg not in target_text:
                continue

        cleaned.append(err)
    return cleaned


# -----------------------------
# 5. 核心 Prompt 与评估逻辑
# -----------------------------
def analyze_translation(client, source_text, target_text, model, direction, philosophy_mode=False):
    if direction == "汉译英 (C-E)":
        special_instruction = ""
        if philosophy_mode:
            special_instruction = """
        【特别诊断指令：中国古典哲学（重点面向船山哲学）英译专项标准】
        当前语料为中国古典哲学文本（尤其是王夫之船山哲学文本）。除常规语言质量外，请重点从比较哲学与跨文化阐释视角进行深度诊断：
        1. 核心义理把关：重点识别是否将“气”“理”“道”“器”“性”等动态生成范畴滑向西方静态实体论或主客二元对立框架。
        2. 警惕容器隐喻（container metaphor）：避免使用将“理”装入“气”内、或将“道”置于“器”外的空间包容表达（如 contained in / resides inside / housed within）。
        3. 倡导重过程、非二元对立的阐释策略：鼓励体现内在条理（coherence / pattern）、动态生成（ceaseless generation / ongoing actualization）与体用不二关系的精准英文学术表达。
        4. 切忌乱贴标签：仅当译文确实存在实体化、二元割裂或容器隐喻偏差时，才在 1.1 Mistranslation 或 2.3 Stylistic Error 中指出并详析；若译文已妥善传达过程性与一体性，应予充分肯定。

        【专项诊断参考范例（Few-shot）】
        - 范例 A（需纠偏）：
          原文：“理在气中”
          学生译文：“Principle is contained inside material force.”
          诊断要点：属于 1.1 Mistranslation (Major)。将“气”机械译为偏物理实体化的 material force，并用 contained inside 构筑了典型的容器隐喻，割裂了船山哲学中“理即气之理”的内在统一关系。建议改译为：“Coherence is inherent within the dynamic patterning of qi.”（或“Principle operates immanently within qi.”）
        - 范例 B（需纠偏）：
          原文：“性日生日成”
          学生译文：“Human nature is a fixed essence given at birth.”
          诊断要点：属于 1.1 Mistranslation (Major)。落入西方静态本质主义（fixed essence）陷阱，完全违背船山哲学强调人性在日用实践与气化流行中不断生成的动态特质。建议改译为：“Human nature is continuously born and actualized day by day.”
        """

        prompt_template = f"""
        你是一名严谨、专业的高校英汉笔译与比较哲学翻译评估专家。请基于以下 MQM 框架对学生的【汉译英】译文进行客观评估：

        【MQM 错误分类及严重度定义】
        1. Accuracy:
           - 1.1 Mistranslation (Major): 核心语义或哲学范畴误译。
           - 1.2 Omission (Major): 关键信息漏译。
           - 1.3 Addition (Minor): 无中生有的增译。
        2. Fluency:
           - 2.1 Grammatical Error (Minor): 英语语法错误（时态、冠词、主谓一致、单复数等）。
           - 2.2 Lexical Error (Minor): 选词不当或搭配不自然。
           - 2.3 Stylistic Error (Major): 明显的中式英语 (Chinglish)、生硬表达或与文本体裁不符的隐喻偏差。
           - 2.4 Misordering (Minor): 语序错误。
        3. Locale:
           - 3.1 Orthographic Error (Trivial): 确凿的拼写、大小写、空格或标点错误。
        4. Style:
           - 3.2 Pragmatic Error (Minor): 语用错误，语气或正式程度明显不符。
        {special_instruction}

        【严格评审准则（必须遵守）】
        1. 允许零报错：如果学生译文忠实原文、语法正确、表达自然，请务必返回空数组 "errors": []，严禁为了凑数而吹毛求疵或捏造错误。
        2. 尊重题干提示词：若中文原文括号内已给出指定英文参考词（如“孝道（filial piety）”），学生使用该词及其合理的单复数/时态变形均视为正确，严禁将其判为选词或风格错误。
        3. 严禁拼写幻觉：标注 3.1 Orthographic Error 前，必须逐字符核对原片段；若建议修改的拼写/空格与学生原译文完全一致，禁止输出该条目。
        4. 输出语言规范：reason 和 overall_comment 必须全部使用专业、流畅的简体中文撰写，禁止无故中英夹杂（引用学生译文原词或规范术语时除外）。

        【输入内容】
        - 中文原文: {source_text}
        - 学生英译文: {target_text}
        """
    else:
        prompt_template = f"""
        你是一名严谨、专业的高校英汉笔译教学专家。请基于以下 MQM 框架对学生的【英译汉】译文进行客观评估：

        【MQM 错误分类及严重度定义】
        1. Accuracy:
           - 1.1 Mistranslation (Major): 核心语义误译（如习语、多义词误判）。
           - 1.2 Omission (Major): 关键信息漏译。
           - 1.3 Addition (Minor): 误导读者的多余增译。
        2. Fluency (重点关注汉语地道性):
           - 2.1 Grammatical Error (Minor): 汉语语法错误（如成分残缺、搭配不当）。
           - 2.2 Lexical Error (Minor): 选词不当（如书面语与口语混用，成语使用不当）。
           - 2.3 Stylistic Error (Major): 翻译腔 / 欧化汉语（如生硬的长定语、滥用“被”字句、滥用代词等）。
           - 2.4 Misordering (Minor): 句法结构错乱，未按汉语逻辑重组语序。
        3. Locale:
           - 3.1 Orthographic Error (Trivial): 错别字、中英文标点混用。
        4. Style:
           - 3.2 Pragmatic Error (Minor): 语用及文体明显不符。

        【严格评审准则（必须遵守）】
        1. 允许零报错：如果学生译文忠实原文、符合汉语表达习惯，请务必返回空数组 "errors": []，严禁吹毛求疵或捏造错误。
        2. 严禁字符幻觉：标注 3.1 错误前必须逐字核对，若无实质错别字或标点错误，禁止输出。
        3. 输出语言规范：reason 和 overall_comment 必须全部使用专业、流畅的简体中文撰写。

        【输入内容】
        - 英文原文: {source_text}
        - 学生中译文: {target_text}
        """

    json_instruction = """
    【输出格式要求】
    请务必以严格的 JSON 格式输出（不要包含多余说明文字），包含以下键值：
    {
        "errors": [
            {
                "category": "主分类（如 Fluency）",
                "error_code": "编号（如 2.3）",
                "error_name": "名称（如 Stylistic Error）",
                "severity": "严重度（Major / Minor / Trivial）",
                "problematic_segment": "必须精确摘录自学生译文的出错片段（漏译可留空）",
                "reason": "使用简体中文撰写，结合翻译技巧给出清晰、准确的成因剖析与修改思路"
            }
        ],
        "overall_comment": "使用简体中文撰写，针对学生本次翻译的综合教学评语",
        "revised_translation": "规范化、地道的参考译文（若原译文已很优秀，可保留原译文或给出更精炼的润色版本）"
    }
    注意：若译文没有明显错误，"errors" 字段必须严格返回 []。
    """

    messages = [
        {
            "role": "system",
            "content": "你是一名严谨客观的高校翻译教学与质量评估专家。请始终使用简体中文进行分析和点评，并严格按照要求的 JSON 结构输出，严禁无中生有地编造错误。"
        },
        {"role": "user", "content": prompt_template + json_instruction}
    ]

    temp = 0.2 if model == "glm-5.4" else 0.1
    raw_content = _call_zhipu_safely(client, model, messages, temp)
    result = _parse_json_response(raw_content)
    result["errors"] = filter_hallucinated_errors(result.get("errors", []), target_text)
    return result


# -----------------------------
# 6. 界面交互布局
# -----------------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 翻译实践区")
    student_id = st.text_input("学生学号/标识", value="Student_01", help="自动记录至飞书云端实证数据池")

    src_label = "中文原文" if "C-E" in translation_direction else "英文原文"
    tgt_label = "学生英译文" if "C-E" in translation_direction else "学生中译文"

    source_text = st.text_area(src_label, height=120)
    student_text = st.text_area(tgt_label, height=120)

    submit_btn = st.button("🚀 提交 AI 诊断", type="primary", use_container_width=True)

with col2:
    st.subheader("📋 AI诊断报告")
    if submit_btn:
        if not api_key or api_key == "在这里填入你申请的智谱API_Key":
            st.warning("⚠️ 教师尚未在后台配置有效的智谱 API Key，系统暂时无法提供诊断。")
        elif not source_text.strip() or not student_text.strip():
            st.warning("⚠️ 原文与译文均不能为空。")
        else:
            # 手动指定模型时只测用户指定的模型；智能分级路由时才启用多模型容灾队列
            candidate_models = (
                get_fallback_models(active_model)
                if routing_mode == "智能分级路由（推荐）"
                else [active_model]
            )
            spinner_tip = (
                f"正在调用旗舰推理模型 {active_model} 进行深度哲学义理诊断（约需 10–30 秒）..."
                if active_model == "glm-5.4"
                else f"AI 助教正在使用 {active_model} 进行 {translation_direction} 诊断..."
            )
            with st.spinner(spinner_tip):
                client = ZhipuAI(api_key=api_key)
                result = None
                used_model = None
                fallback_reasons = []
                last_error = None

                for idx, candidate in enumerate(candidate_models):
                    try:
                        result = analyze_translation(
                            client,
                            source_text,
                            student_text,
                            candidate,
                            translation_direction,
                            philosophy_mode=enable_philosophy_mode
                        )
                        used_model = candidate
                        break
                    except Exception as api_err:
                        err_text = str(api_err)
                        last_error = api_err
                        if _is_switchable_api_error(err_text) and idx < len(candidate_models) - 1:
                            reason_tag = "余额不足(1113)" if ("1113" in err_text or "余额不足" in err_text) else "高峰拥堵(1305)"
                            fallback_reasons.append(f"`{candidate}` {reason_tag}")
                            time.sleep(0.6)
                            continue
                        break

                if result is not None:
                    ok, msg = save_log(
                        student_id,
                        translation_direction,
                        source_text,
                        student_text,
                        result
                    )
                    st.session_state.last_result = result
                    st.session_state.last_used_model = used_model
                    if fallback_reasons:
                        st.session_state.last_fallback_note = (
                            f"主模型触发限流或余额限制（{' → '.join(fallback_reasons)}），"
                            f"已自动无感切换至 **`{used_model}`** 完成本次诊断。"
                        )
                    else:
                        st.session_state.last_fallback_note = ""

                    if ok:
                        st.toast(f"✅ {msg}")
                    else:
                        st.warning(f"⚠️ 诊断已完成，但云端保存失败：{msg}")
                else:
                    st.session_state.last_result = None
                    st.session_state.last_used_model = None
                    st.session_state.last_fallback_note = ""
                    if fallback_reasons:
                        st.error(
                            f"系统调用异常（已依次尝试 {' → '.join(fallback_reasons)} 仍未成功）: {str(last_error)}"
                        )
                    else:
                        st.error(f"模型 `{active_model}` 调用异常: {str(last_error)}")

    if st.session_state.last_result is not None:
        result = st.session_state.last_result
        if st.session_state.last_fallback_note:
            st.info(f"🔀 {st.session_state.last_fallback_note}")
        if st.session_state.last_used_model:
            st.caption(f"本次诊断执行模型：`{st.session_state.last_used_model}`")

        errors = result.get("errors", [])
        if errors:
            st.error(f"🔍 检测到 {len(errors)} 处典型错误：")
            for err in errors:
                with st.expander(
                    f"[{err.get('error_code')}] {err.get('error_name')} ({err.get('severity')})",
                    expanded=True
                ):
                    st.markdown(f"**🔴 出错片段：** `{err.get('problematic_segment', 'N/A')}`")
                    st.markdown(f"**📖 成因剖析：** {err.get('reason', '')}")
        else:
            st.success("🎉 译文质量极佳，未检测到显著错误！")

        st.markdown("---")
        st.markdown("#### 💡 优化建议")
        st.info(f"**参考译文：** {result.get('revised_translation', '')}")
        st.caption(f"**教学评语：** {result.get('overall_comment', '')}")

# -----------------------------
# 7. 教师后台数据池（实时拉取飞书云端数据）
# -----------------------------
st.divider()
st.subheader("📁 教师后台：飞书云端语料与诊断日志")

if st.button("🔄 刷新云端数据集"):
    st.cache_data.clear()
    st.session_state.resolved_app_tokens = {}

df_logs, load_err = load_logs_from_feishu()

if load_err:
    st.warning(f"⚠️ 暂无法连接飞书数据池：{load_err}")
elif df_logs.empty:
    st.info("📭 飞书多维表格目前为空。提交一次 AI 诊断后，点击上方「刷新云端数据集」即可预览并导出。")
else:
    st.caption(f"☁️ 当前飞书云端已永久归档 **{len(df_logs)}** 条诊断记录")
    st.dataframe(df_logs.tail(20), use_container_width=True)

    csv_bytes = df_logs.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ 导出云端完整标注数据集 (CSV)",
        data=csv_bytes,
        file_name=f"MQM_AI_TPACK_Dataset_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
        type="secondary"
    )
