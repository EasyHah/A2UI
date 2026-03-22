# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
from typing import Any

from schema import PhotoCoachAnalysis, PhotoCoachCompareResult

SURFACE_ID = "default"


def _lit(s: str) -> dict[str, str]:
    return {"literalString": s}


def _text(cid: str, text: str, *, usage_hint: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"text": _lit(text)}
    if usage_hint:
        payload["usageHint"] = usage_hint
    return {"id": cid, "component": {"Text": payload}}


def _icon(cid: str, name: str) -> dict[str, Any]:
    return {"id": cid, "component": {"Icon": {"name": _lit(name)}}}


def _image(
    cid: str,
    url: str,
    *,
    fit: str = "contain",
    usage_hint: str = "header",
    weight: float | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": cid,
        "component": {
            "Image": {"url": _lit(url), "fit": fit, "usageHint": usage_hint}
        },
    }
    if weight is not None:
        entry["weight"] = weight
    return entry


def _row(
    cid: str,
    children: list[str],
    *,
    alignment: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"children": {"explicitList": children}}
    if alignment:
        payload["alignment"] = alignment
    return {"id": cid, "component": {"Row": payload}}


def _column(
    cid: str,
    children: list[str],
    *,
    alignment: str | None = None,
    distribution: str | None = None,
    weight: float | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"children": {"explicitList": children}}
    if alignment:
        payload["alignment"] = alignment
    if distribution:
        payload["distribution"] = distribution
    entry: dict[str, Any] = {"id": cid, "component": {"Column": payload}}
    if weight is not None:
        entry["weight"] = weight
    return entry


def _list(
    cid: str,
    children: list[str],
    *,
    direction: str = "vertical",
) -> dict[str, Any]:
    return {
        "id": cid,
        "component": {
            "List": {"direction": direction, "children": {"explicitList": children}}
        },
    }


def _card(cid: str, child: str) -> dict[str, Any]:
    return {"id": cid, "component": {"Card": {"child": child}}}


def _divider(cid: str, *, axis: str = "horizontal") -> dict[str, Any]:
    return {"id": cid, "component": {"Divider": {"axis": axis}}}


def _tabs(cid: str, tab_items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"id": cid, "component": {"Tabs": {"tabItems": tab_items}}}


def _kv_rows(
    prefix: str, rows: list[tuple[str, str]], *, label_hint: str = "body"
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build a vertical list of key/value rows.

    Returns:
      (row_component_ids, components)
    """

    comp_ids: list[str] = []
    comps: list[dict[str, Any]] = []
    for i, (k, v) in enumerate(rows):
        row_id = f"{prefix}-kvrow-{i}"
        k_id = f"{prefix}-kvkey-{i}"
        v_id = f"{prefix}-kvval-{i}"
        comp_ids.append(row_id)
        comps.append(_text(k_id, k, usage_hint=label_hint))
        comps.append(_text(v_id, v))
        comps.append(_row(row_id, [k_id, v_id], alignment="center"))
    return comp_ids, comps


def _format_scene_tags(tags: list[str]) -> str:
    clean = [t.strip() for t in tags if t and t.strip()]
    return "、".join(clean) if clean else "—"


def _analysis_view_components(
    *,
    prefix: str,
    original_url: str,
    overlay_url: str,
    analysis: PhotoCoachAnalysis,
    include_debug_tab: bool,
) -> tuple[str, list[dict[str, Any]]]:
    """Returns (root_component_id, components) for a single-photo analysis UI."""

    p = prefix
    components: list[dict[str, Any]] = []

    # --- Summary card -----------------------------------------------------
    summary_col = f"{p}-summary-col"
    summary_card = f"{p}-summary-card"
    title_id = f"{p}-title"
    subtitle_id = f"{p}-subtitle"

    subtitle = (
        f"置信度 {analysis.confidence:.2f}  |  场景 { _format_scene_tags(analysis.scene_tags) }"
    )
    components.extend(
        [
            _text(title_id, f"总分 {analysis.overall_score}/100", usage_hint="h2"),
            _text(subtitle_id, subtitle, usage_hint="caption"),
            _column(summary_col, [title_id, subtitle_id]),
            _card(summary_card, summary_col),
        ]
    )

    # --- Image tabs -------------------------------------------------------
    orig_img_id = f"{p}-img-original"
    ov_img_id = f"{p}-img-overlay"
    debug_text_id = f"{p}-debug-text"
    image_tabs_id = f"{p}-image-tabs"

    components.append(_image(orig_img_id, original_url, usage_hint="header", fit="contain"))
    components.append(_image(ov_img_id, overlay_url, usage_hint="header", fit="contain"))

    tab_items = [
        {"title": _lit("原图"), "child": orig_img_id},
        {"title": _lit("叠加(网格/地平线/裁切)"), "child": ov_img_id},
    ]
    if include_debug_tab:
        debug_json = json.dumps(analysis.model_dump(), ensure_ascii=False, indent=2)
        components.append(_text(debug_text_id, f"```json\n{debug_json}\n```"))
        tab_items.append({"title": _lit("Debug JSON"), "child": debug_text_id})

    components.append(_tabs(image_tabs_id, tab_items))

    # --- Dimension score card --------------------------------------------
    ds = analysis.dimension_scores
    score_card = f"{p}-score-card"
    score_col = f"{p}-score-col"
    score_title = f"{p}-score-title"
    score_rows_col = f"{p}-score-rows"

    dim_rows = [
        ("构图", f"{ds.composition}"),
        ("光线", f"{ds.light}"),
        ("色彩", f"{ds.color}"),
        ("清晰", f"{ds.sharpness}"),
        ("层次", f"{ds.depth}"),
        ("氛围", f"{ds.mood}"),
    ]
    row_ids, row_comps = _kv_rows(f"{p}-score", dim_rows, label_hint="body")
    components.extend(row_comps)
    components.extend(
        [
            _text(score_title, "维度评分", usage_hint="h4"),
            _column(score_rows_col, row_ids),
            _column(score_col, [score_title, score_rows_col]),
            _card(score_card, score_col),
        ]
    )

    # --- CV evidence card -------------------------------------------------
    ev = analysis.cv_evidence
    cv_card = f"{p}-cv-card"
    cv_col = f"{p}-cv-col"
    cv_title = f"{p}-cv-title"
    cv_rows_col = f"{p}-cv-rows"

    tilt = "未知" if ev.tilt_degrees is None else f"{ev.tilt_degrees:.2f} deg"
    horizon = "未检测" if analysis.overlays.horizon_line is None else "已检测"
    wb_hint = ev.wb_bias_hint.strip() or "—"

    cv_rows: list[tuple[str, str]] = [
        ("倾斜角", tilt),
        ("地平线", horizon),
        ("高光剪切", f"{ev.highlight_clip_ratio:.3f}"),
        ("暗部剪切", f"{ev.shadow_clip_ratio:.3f}"),
        ("清晰度(lap var)", f"{ev.laplacian_var:.4f}"),
        ("边缘密度", f"{ev.edge_density:.3f}"),
        ("白平衡倾向", wb_hint),
    ]

    cv_row_ids, cv_row_comps = _kv_rows(f"{p}-cv", cv_rows, label_hint="body")
    components.extend(cv_row_comps)

    extra_children: list[str] = [cv_title, cv_rows_col]
    crop_ids: list[str] = []
    if analysis.overlays.crop_rects:
        crop_header = f"{p}-crop-header"
        components.append(_text(crop_header, "裁切建议", usage_hint="h5"))
        extra_children.append(crop_header)

        for i, r in enumerate(analysis.overlays.crop_rects):
            crop_id = f"{p}-crop-{i}"
            crop_ids.append(crop_id)
            msg = (
                f"({r.x:.2f},{r.y:.2f}) w={r.w:.2f} h={r.h:.2f}  —  {r.reason}"
            )
            components.append(_text(crop_id, msg))
            extra_children.append(crop_id)

    components.extend(
        [
            _text(cv_title, "CV 体检 (可量化证据)", usage_hint="h4"),
            _column(cv_rows_col, cv_row_ids),
            _column(cv_col, extra_children),
            _card(cv_card, cv_col),
        ]
    )

    # --- Findings card ----------------------------------------------------
    findings_card = f"{p}-findings-card"
    findings_col = f"{p}-findings-col"
    findings_title = f"{p}-findings-title"
    findings_list = f"{p}-findings-list"

    finding_child_ids: list[str] = []
    for i, f in enumerate(analysis.key_findings):
        item_col = f"{p}-finding-{i}-col"
        item_card = f"{p}-finding-{i}-card"
        row = f"{p}-finding-{i}-row"
        icon = f"{p}-finding-{i}-icon"
        title = f"{p}-finding-{i}-title"
        ev_id = f"{p}-finding-{i}-ev"

        icon_name = "error" if f.type == "issue" else "check_circle"
        title_text = f"{f.title}  (严重度 {f.severity}/5)"

        components.extend(
            [
                _icon(icon, icon_name),
                _text(title, title_text, usage_hint="h5"),
                _row(row, [icon, title], alignment="center"),
                _text(ev_id, f.evidence),
                _column(item_col, [row, ev_id]),
                _card(item_card, item_col),
            ]
        )
        finding_child_ids.append(item_card)

    if not finding_child_ids:
        empty_id = f"{p}-findings-empty"
        components.append(_text(empty_id, "暂无关键发现。"))
        finding_child_ids = [empty_id]

    components.extend(
        [
            _text(findings_title, "关键发现", usage_hint="h4"),
            _list(findings_list, finding_child_ids, direction="vertical"),
            _column(findings_col, [findings_title, findings_list]),
            _card(findings_card, findings_col),
        ]
    )

    # --- Edit recipe card -------------------------------------------------
    recipe = analysis.edit_recipe
    edit_card = f"{p}-edit-card"
    edit_col = f"{p}-edit-col"
    edit_title = f"{p}-edit-title"
    edit_rows_col = f"{p}-edit-rows"

    edit_rows = [
        ("曝光", f"{recipe.exposure:+d}"),
        ("对比", f"{recipe.contrast:+d}"),
        ("高光", f"{recipe.highlights:+d}"),
        ("阴影", f"{recipe.shadows:+d}"),
        ("白色色阶", f"{recipe.whites:+d}"),
        ("黑色色阶", f"{recipe.blacks:+d}"),
        ("色温", f"{recipe.temp:+d}"),
        ("自然饱和度", f"{recipe.vibrance:+d}"),
        ("饱和度", f"{recipe.saturation:+d}"),
        ("去朦胧", f"{recipe.dehaze:+d}"),
        ("清晰度", f"{recipe.clarity:+d}"),
    ]
    edit_row_ids, edit_row_comps = _kv_rows(f"{p}-edit", edit_rows, label_hint="body")
    components.extend(edit_row_comps)
    components.extend(
        [
            _text(edit_title, "后期配方 (滑杆建议)", usage_hint="h4"),
            _column(edit_rows_col, edit_row_ids),
            _column(edit_col, [edit_title, edit_rows_col]),
            _card(edit_card, edit_col),
        ]
    )

    # --- Reshoot plan card ------------------------------------------------
    rp = analysis.reshoot_plan
    reshoot_card = f"{p}-reshoot-card"
    reshoot_col = f"{p}-reshoot-col"
    reshoot_title = f"{p}-reshoot-title"
    vp_id = f"{p}-reshoot-vp"
    fl_id = f"{p}-reshoot-fl"
    tw_id = f"{p}-reshoot-tw"

    components.extend(
        [
            _text(reshoot_title, "补拍计划", usage_hint="h4"),
            _text(vp_id, f"机位/前景: {rp.vantage_point}"),
            _text(fl_id, f"焦段/镜头: {rp.focal_length_hint}"),
            _text(tw_id, f"时间/天气: {rp.time_weather_hint}"),
        ]
    )

    checklist_ids: list[str] = []
    if rp.checklist:
        ck_title = f"{p}-reshoot-ck-title"
        ck_list = f"{p}-reshoot-ck-list"
        components.append(_text(ck_title, "Checklist", usage_hint="h5"))
        for i, item in enumerate(rp.checklist):
            item_id = f"{p}-reshoot-ck-{i}"
            checklist_ids.append(item_id)
            components.append(_text(item_id, f"• {item}"))
        components.append(_list(ck_list, checklist_ids, direction="vertical"))
        reshoot_children = [reshoot_title, vp_id, fl_id, tw_id, ck_title, ck_list]
    else:
        reshoot_children = [reshoot_title, vp_id, fl_id, tw_id]

    components.extend(
        [
            _column(reshoot_col, reshoot_children),
            _card(reshoot_card, reshoot_col),
        ]
    )

    # --- Root column ------------------------------------------------------
    root_id = f"{p}-root-column"
    root_children = [
        summary_card,
        image_tabs_id,
        score_card,
        cv_card,
        findings_card,
        edit_card,
        reshoot_card,
    ]
    components.append(_column(root_id, root_children))

    return root_id, components


def build_result_surface(
    *, original_url: str, overlay_url: str, analysis: PhotoCoachAnalysis
) -> list[dict[str, Any]]:
    root_id, components = _analysis_view_components(
        prefix="one",
        original_url=original_url,
        overlay_url=overlay_url,
        analysis=analysis,
        include_debug_tab=True,
    )

    return [
        {
            "beginRendering": {
                "surfaceId": SURFACE_ID,
                "root": root_id,
                "styles": {"primaryColor": "#2563EB", "font": "Roboto"},
            }
        },
        {
            "surfaceUpdate": {
                "surfaceId": SURFACE_ID,
                "components": components,
            }
        },
    ]


def build_compare_surface(
    *,
    original_url_a: str,
    overlay_url_a: str,
    analysis_a: PhotoCoachAnalysis,
    original_url_b: str,
    overlay_url_b: str,
    analysis_b: PhotoCoachAnalysis,
    compare: PhotoCoachCompareResult,
) -> list[dict[str, Any]]:
    a_root, a_components = _analysis_view_components(
        prefix="a",
        original_url=original_url_a,
        overlay_url=overlay_url_a,
        analysis=analysis_a,
        include_debug_tab=False,
    )
    b_root, b_components = _analysis_view_components(
        prefix="b",
        original_url=original_url_b,
        overlay_url=overlay_url_b,
        analysis=analysis_b,
        include_debug_tab=False,
    )

    components: list[dict[str, Any]] = []
    components.extend(a_components)
    components.extend(b_components)

    # --- Compare summary tab ----------------------------------------------
    summary_root = "compare-summary-root"
    summary_col = "compare-summary-col"
    summary_card = "compare-summary-card"
    title_id = "compare-title"
    conf_id = "compare-confidence"
    a_line_id = "compare-a-line"
    b_line_id = "compare-b-line"
    sum_id = "compare-summary-text"

    better_text = (
        "整体接近 (Tie)" if compare.better == "tie" else f"更推荐 {compare.better}"
    )
    components.extend(
        [
            _text(title_id, better_text, usage_hint="h2"),
            _text(conf_id, f"对比置信度 {compare.confidence:.2f}", usage_hint="caption"),
            _text(
                a_line_id,
                "A "
                f"总分 {analysis_a.overall_score} | 构图 {analysis_a.dimension_scores.composition} "
                f"光线 {analysis_a.dimension_scores.light} 色彩 {analysis_a.dimension_scores.color} "
                f"清晰 {analysis_a.dimension_scores.sharpness} 层次 {analysis_a.dimension_scores.depth} "
                f"氛围 {analysis_a.dimension_scores.mood}",
                usage_hint="caption",
            ),
            _text(
                b_line_id,
                "B "
                f"总分 {analysis_b.overall_score} | 构图 {analysis_b.dimension_scores.composition} "
                f"光线 {analysis_b.dimension_scores.light} 色彩 {analysis_b.dimension_scores.color} "
                f"清晰 {analysis_b.dimension_scores.sharpness} 层次 {analysis_b.dimension_scores.depth} "
                f"氛围 {analysis_b.dimension_scores.mood}",
                usage_hint="caption",
            ),
            _text(sum_id, compare.summary),
            _column(summary_col, [title_id, conf_id, a_line_id, b_line_id, sum_id]),
            _card(summary_card, summary_col),
        ]
    )

    # Deltas card
    deltas = compare.deltas
    deltas_card = "compare-deltas-card"
    deltas_col = "compare-deltas-col"
    deltas_title = "compare-deltas-title"
    delta_rows_col = "compare-deltas-rows"

    delta_rows = [
        ("总分(B-A)", f"{deltas.overall:+d}"),
        ("构图", f"{deltas.composition:+d}"),
        ("光线", f"{deltas.light:+d}"),
        ("色彩", f"{deltas.color:+d}"),
        ("清晰", f"{deltas.sharpness:+d}"),
        ("层次", f"{deltas.depth:+d}"),
        ("氛围", f"{deltas.mood:+d}"),
    ]
    delta_row_ids, delta_row_comps = _kv_rows("compare-deltas", delta_rows)
    components.extend(delta_row_comps)
    components.extend(
        [
            _text(deltas_title, "主要差异 (以B-A计)", usage_hint="h4"),
            _column(delta_rows_col, delta_row_ids),
            _column(deltas_col, [deltas_title, delta_rows_col]),
            _card(deltas_card, deltas_col),
        ]
    )

    # Image compare tabs (original/overlay)
    img_tabs = "compare-image-tabs"

    def _side_by_side(
        *, prefix: str, left_label: str, left_url: str, right_label: str, right_url: str
    ) -> tuple[str, list[dict[str, Any]]]:
        row_id = f"{prefix}-row"
        left_col = f"{prefix}-left-col"
        right_col = f"{prefix}-right-col"
        left_title = f"{prefix}-left-title"
        right_title = f"{prefix}-right-title"
        left_img = f"{prefix}-left-img"
        right_img = f"{prefix}-right-img"

        comps = [
            _text(left_title, left_label, usage_hint="h5"),
            _image(left_img, left_url, usage_hint="largeFeature", fit="contain"),
            _column(left_col, [left_title, left_img], weight=1),
            _text(right_title, right_label, usage_hint="h5"),
            _image(right_img, right_url, usage_hint="largeFeature", fit="contain"),
            _column(right_col, [right_title, right_img], weight=1),
            _row(row_id, [left_col, right_col], alignment="center"),
        ]
        return row_id, comps

    orig_row_id, orig_row_comps = _side_by_side(
        prefix="compare-orig",
        left_label=f"A  ({analysis_a.overall_score}/100)",
        left_url=original_url_a,
        right_label=f"B  ({analysis_b.overall_score}/100)",
        right_url=original_url_b,
    )
    ov_row_id, ov_row_comps = _side_by_side(
        prefix="compare-ov",
        left_label="A 叠加",
        left_url=overlay_url_a,
        right_label="B 叠加",
        right_url=overlay_url_b,
    )
    components.extend(orig_row_comps)
    components.extend(ov_row_comps)

    components.append(
        _tabs(
            img_tabs,
            [
                {"title": _lit("原图对比"), "child": orig_row_id},
                {"title": _lit("叠加对比"), "child": ov_row_id},
            ],
        )
    )

    # Debug tab (full compare json)
    debug_id = "compare-debug-text"
    debug_json = json.dumps(compare.model_dump(), ensure_ascii=False, indent=2)
    components.append(_text(debug_id, f"```json\n{debug_json}\n```"))

    # Summary root column contents
    components.append(_column(summary_root, [summary_card, deltas_card, img_tabs]))

    # --- Top-level tabs ---------------------------------------------------
    top_tabs_id = "compare-tabs"
    components.append(
        _tabs(
            top_tabs_id,
            [
                {"title": _lit("对比结论"), "child": summary_root},
                {"title": _lit("Photo A"), "child": a_root},
                {"title": _lit("Photo B"), "child": b_root},
                {"title": _lit("Debug JSON"), "child": debug_id},
            ],
        )
    )

    root_id = "root-column"
    components.append(_column(root_id, [top_tabs_id]))

    return [
        {
            "beginRendering": {
                "surfaceId": SURFACE_ID,
                "root": root_id,
                "styles": {"primaryColor": "#2563EB", "font": "Roboto"},
            }
        },
        {"surfaceUpdate": {"surfaceId": SURFACE_ID, "components": components}},
    ]


def build_error_surface(message: str) -> list[dict[str, Any]]:
    root_id = "root-column"
    title_id = "error-title"
    msg_id = "error-message"
    components = [
        _text(title_id, "Photo Coach", usage_hint="h2"),
        _text(msg_id, message),
        _column(root_id, [title_id, msg_id]),
    ]
    return [
        {
            "beginRendering": {
                "surfaceId": SURFACE_ID,
                "root": root_id,
                "styles": {"primaryColor": "#D32F2F", "font": "Roboto"},
            }
        },
        {"surfaceUpdate": {"surfaceId": SURFACE_ID, "components": components}},
    ]
