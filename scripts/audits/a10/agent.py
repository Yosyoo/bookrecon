"""Live publication design agent. No cached actions or output publication."""

import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import cv2
import pdfplumber
import typst
from pydantic import ValidationError

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import designer_prompt, designer_tools
from bookrecon.ir.region_graph import Composition, RegionGraph, vertical_route
from bookrecon.measure.components import components, field_evidence, ink_color, matrix_columns
from bookrecon.solver.paragraph_optics import ParagraphOptics, diagnose_stream_optics
from bookrecon.vlm_client import call_mllm_vision, record_model_calls, verified_vision

from ..a92.scan import read, write
from ..a93.assist import build
from ..a93.region import boxes, transitions
from ..a93.render import trial
from ..a93.report import inspect
from .breaks import measure_breaks
from .fit import solve


def prepare(root, source):
    root.mkdir(mode=0o700, parents=True)
    split = read(source / "split.json")
    write(root / "split.json", split)
    for i in range(len(split)):
        d = root / str(i)
        d.mkdir()
        src = source / str(i)
        for name in [
            "scan.png",
            "ocr.json",
            "assets.json",
            "regions.json",
            "theme.json",
            "note.json",
        ]:
            shutil.copyfile(src / name, d / name)
        for k in read(d / "assets.json"):
            if not k.startswith("I") or not k[1:].isdigit():
                raise ValueError("bad asset ID")
            shutil.copyfile(src / (k + ".png"), d / (k + ".png"))


class Studio:
    def __init__(self, d, arm="A"):
        if arm not in ("A", "B", "C"):
            raise ValueError("unknown arm")
        self.arm = arm
        self.d = d
        self.rows = boxes(d)
        self.assets = read(d / "assets.json")
        self.scan = cv2.imread(str(d / "scan.png"))
        self.size = read(d / "ocr.json")["size"]
        self.scale = self.scan.shape[1] / self.size[0]
        self.paint = components(self.scan, self.assets, self.scale)
        self.theme = read(d / "theme.json")
        self.current = None
        self.viewed = None
        self.count = 0
        self.state = {
            "page": self.size,
            "theme": self.theme,
            "assets_xywh": self.assets,
            "regions_id_box_type": [r[:3] for r in self.rows],
            "candidates_by_id": {k: dict(enumerate(v, 1)) for k, v in self.paint.items()},
            "measured": {},
            "log": [],
        }
        self.state["inside_images"] = {
            k: [
                i
                for i, (a, b, c, t), _, _ in self.rows
                if x <= a < c <= x + w and y <= b < t <= y + h
            ]
            for k, (x, y, w, h) in self.assets.items()
        }
        self.state["column_route_suggestion"] = vertical_route(self.rows)
        if arm == "C":
            from bookrecon.ir.measured_tracks import sketch

            enclosed = {i for ids in self.state["inside_images"].values() for i in ids}
            frames = {f"R{i}": r for i, r, _, _ in self.rows if i not in enclosed}
            frames.update({k: [x, y, x + w, y + h] for k, (x, y, w, h) in self.assets.items()})
            self.state["whitespace_cut_hint"] = sketch(frames, self.size, self.theme["pt"])
        self.colors = {}
        self.drafts = {}
        self.images = []
        self.crops = set()
        self.proposals = set()
        self.done = False
        self.selected = None
        self.pending = None
        self.state["inspected_trials"] = []

    def measure(self, regions):
        ids = regions or list(range(1, len(self.rows) + 1))
        for i in ids:
            if type(i) != int or i < 1 or i > len(self.rows):
                raise ValueError("unknown region")
            _, rect, _, data = self.rows[i - 1]
            self.colors[i] = ink_color(self.scan, rect, self.scale)
            self.state["measured"][i] = {"rows": data, "ink": self.colors[i]}
            if len(data) >= 3 and "pitch" in self.theme:
                x, y, r, b = [max(0, round(v * self.scale)) for v in rect]
                crop = self.scan[y:b, x:r]
                if crop.size:
                    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    try:
                        observed = ParagraphOptics.measure(
                            gray_crop, self.scale, self.theme["pitch"]
                        )
                        self.state["measured"][i]["ink_geometry_pt"] = {
                            "first_offset": round(observed.first_indent, 2),
                            "width": round(observed.body_width, 2),
                            "pitch": round(observed.pitch, 2),
                        }
                    except ValueError:
                        try:
                            blk = ParagraphOptics.measure_block(
                                gray_crop, self.scale, self.theme["pitch"]
                            )
                        except ValueError:
                            continue
                        geom = {
                            "width": round(blk.body_width, 2),
                            "pitch": round(blk.pitch, 2),
                            "paragraphs": blk.paragraph_count,
                        }
                        if blk.first_paragraph_indent is not None:
                            geom["first_offset"] = round(blk.first_paragraph_indent, 2)
                        if blk.indented_offsets:
                            geom["indented_offsets"] = [round(v, 2) for v in blk.indented_offsets]
                        if blk.flush_count:
                            geom["flush_paragraphs"] = blk.flush_count
                        if blk.wrap_shifted:
                            geom["wrap_shifted"] = True
                        self.state["measured"][i]["ink_geometry_pt"] = geom
        if len(self.colors) == len(self.rows):
            self.state["transitions"] = transitions(self.rows)
            self.state["field_pairs"] = field_evidence(
                self.rows, read(self.d / "ocr.json")["rows"], self.theme["pt"]
            )
        return {"measured": ids}

    def recognize(self):
        from bookrecon.content.formula_onnx import recognize_page_display_formulas_onnx
        from bookrecon.formula_markup import raw_latex

        candidates = {tuple(rect): i for i, rect, kind, _ in self.rows if kind == "display_formula"}
        detections = [{"label": "display_formula", "bbox_bp": r} for r in candidates]
        results = recognize_page_display_formulas_onnx(
            cv2.cvtColor(self.scan, cv2.COLOR_BGR2GRAY), detections, *self.size
        )
        for result in results:
            try:
                self.drafts[candidates[tuple(result.bbox_bp)]] = raw_latex(result.latex)
            except ValueError:
                continue
        self.state["formula_drafts"] = self.drafts
        return {
            "available": list(self.drafts),
            "unresolved": sorted(set(candidates.values()) - self.drafts.keys()),
        }

    def crop(self, region):
        if type(region) != int or not 1 <= region <= len(self.rows):
            raise ValueError("unknown crop")
        self.crops.add((self.current, region))
        rect = self.rows[region - 1][1]
        em = self.theme["pt"]
        images = [self.scan]
        if self.current:
            images.append(cv2.imread(str(self.current / "render-000.png")))
        for image in images:
            sc = image.shape[1] / self.size[0]
            x, y, r, b = [
                max(0, round((p + delta) * sc))
                for p, delta in zip(rect, (-em, -em, em, em), strict=True)
            ]
            self.images.append(cv2.resize(image[y:b, x:r], None, fx=1.5, fy=1.5))
        return {
            "region": region,
            "images_after_scan": "scan crop, then current render crop if available",
        }

    def compose(self, **args):
        if ("grid" in args) != (self.arm == "C") or (self.arm == "C" and not args.get("grid")):
            raise ValueError("only C requires a grid")
        if self.arm == "C" and "width" in args:
            raise ValueError("use relative tracks to change grid width")
        if self.arm == "A" and "treatments" in args:
            raise ValueError("treatments unavailable")
        return self.render_graph(args, self.state.get("fit_used", False))

    def regrid(self, grid):
        if self.arm != "C" or not self.current or self.current != self.viewed:
            raise ValueError("requires an inspected free layout")
        return self.render_graph({**self.state["current"], "grid": grid}, False)

    def fit(self, defect):
        if not self.current or self.viewed != self.current:
            raise ValueError("inspect first")
        return {"diagnosis": defect, **self.render_graph(self.state["current"], True)}

    def correct(self, defect, patches, affected_neighbors=None):
        from bookrecon.formula_markup import raw_latex

        if not self.current or self.current != self.viewed:
            raise ValueError("inspect first")
        if not isinstance(patches, list) or not 1 <= len(patches) <= 8:
            raise ValueError("expected 1 to 8 corrections")
        neighbors = set()
        if affected_neighbors is not None:
            if not isinstance(affected_neighbors, list) or any(
                type(n) is not int or n < 1 or n > len(self.rows) for n in affected_neighbors
            ):
                raise ValueError("affected_neighbors must be valid region IDs")
            neighbors = set(affected_neighbors)
        active = read(self.current / "graph.json")["formulas"]
        revised = {}
        for patch in patches:
            i = patch["region"]
            if type(i) != int or str(i) not in active or i in revised:
                raise ValueError("correct only displayed formulas in this trial, once each")
            latex = patch["latex"]
            if not isinstance(latex, str) or len(latex) > 1800 or "#" in latex:
                raise ValueError("expected short bare LaTeX")
            revised[i] = raw_latex(latex)
        updated = self.drafts | revised
        result = self.render_graph(
            self.state["current"],
            self.state["fit_used"],
            updated,
            scope=set(revised),
            cleared_neighbors=neighbors,
        )
        self.drafts = updated
        self.state["formula_drafts"] = updated
        return {"diagnosis": defect, "corrected": list(revised), **result}

    def render_graph(self, args, fit, drafts=None, *, scope=None, cleared_neighbors=()):
        if len(self.colors) != len(self.rows):
            raise ValueError("measure all remaining regions before composition")
        composition = Composition.model_validate(args)
        graph = RegionGraph.bind(
            composition,
            self.rows,
            self.assets,
            self.paint,
            self.colors,
            self.drafts if drafts is None else drafts,
        )
        signature = (graph.model_dump_json(), fit)
        if signature in self.proposals:
            raise ValueError("identical proposal; change a different property")
        self.proposals.add(signature)
        self.count += 1
        dest = self.d / f"H{self.count:02}"
        dest.mkdir()
        write(dest / "graph.json", graph.model_dump())
        restoration = None
        try:
            if drafts is not None and scope and self.current:
                from .ownership import freeze

                if read(self.current / "report.json")["pages"] == 1:
                    restoration = freeze(
                        self.current, dest, scope, cleared_neighbors=cleared_neighbors
                    )
            if fit:
                plan, samples = solve(self.d, graph, self.rows)
                write(dest / "search.json", samples)
            else:
                plan = build(
                    self.d,
                    [s.model_dump() for s in composition.streams],
                    self.rows,
                    {"tight": 1 / 12, "normal": 0.25, "wide": 0.5}[composition.width],
                    graph=graph,
                )
            write(dest / "proposal.json", plan)
            result = trial(dest, graph=graph)
        except (ValueError, KeyError, TypeError, typst.TypstError) as exc:
            write(dest / "report.json", {"error": str(exc)[:400]})
            raise ValueError(f"trial {self.count} rejected: {str(exc)[:260]}") from exc
        write(dest / "report.json", result)
        checks = inspect(dest)
        write(dest / "checks.json", checks)
        breaks = measure_breaks(read(self.d / "ocr.json")["rows"], dest / "trial.pdf")
        write(dest / "breaks.json", breaks)
        if result["pages"] > 1:
            with pdfplumber.open(dest / "trial.pdf") as doc:
                result["spill_text"] = [p.extract_text()[:120] for p in doc.pages[1:]]
        if scope:
            from .inverse import verify_scope

            try:
                verify_scope(self.current, dest, self.size, scope)
            except ValueError as rejection:
                # Only an exact restoration in a precomputed mask is eligible.
                if drafts is None or not (dest / "scope.json").exists():
                    raise
                from .ownership import explain, restored

                try:
                    details = explain(self.current, dest)
                except (ValueError, typst.TypstError, OSError) as exc:
                    write(dest / "attribution-failure.json", str(exc)[:180])
                    raise rejection from exc
                if restoration is None or not restored(self.current, dest, details, restoration):
                    blocked = (
                        read(dest / "frozen-scope.json")["protected_frames"]
                        if restoration is not None
                        else {}
                    )
                    raise ValueError(
                        f"{rejection}, removed old overhang={details['old_overhang_removed']}px, "
                        f"new overhang={details['new_overhang_introduced']}px, "
                        f"unattributed={details['other_outside']}px, "
                        f"old ink in protected frames={blocked}, "
                        f"other layout changes={details['control_changes']}px"
                    ) from rejection
        optical_diagnostics = self._diagnose_trial_optics(dest, plan, graph)
        if optical_diagnostics:
            write(dest / "optical-diagnostics.json", optical_diagnostics)
        self.current = dest
        self.state["current"] = composition.model_dump()
        self.state["trial"] = dest.name
        self.state["fit_used"] = fit
        self.state["inspection_required"] = True
        payload = {
            **{
                k: v
                for k, v in result.items()
                if k not in {"anchors", "found", "same", "within_5pt", "median_pt"}
            },
            "collisions": sum(p["collisions"] for p in checks["pages"]),
            "outside": sum(p["outside"] for p in checks["pages"]),
            "spill_chars": sum(p["chars"] for p in checks["pages"][1:]),
            "missing_text_layer": checks["missing"],
            "line_endings": breaks,
            "trial": dest.name,
        }
        if optical_diagnostics:
            payload["optical_diagnostics"] = optical_diagnostics
        return payload

    def _diagnose_trial_optics(self, dest, plan, graph):
        """Detect structural choices (e.g. plain vs indented) that block continuous optimization."""
        if "pitch" not in self.theme or "pt" not in self.theme:
            return []
        render_path = dest / "render-000.png"
        if not render_path.is_file():
            return []
        trial_gray = cv2.imread(str(render_path), 0)
        if trial_gray is None:
            return []
        scan_gray = cv2.cvtColor(self.scan, cv2.COLOR_BGR2GRAY)
        scan_gray = cv2.resize(scan_gray, trial_gray.shape[::-1], interpolation=cv2.INTER_AREA)
        from .inverse import slots

        frames = dict(slots(plan["tree"], [0, 0, *self.size], {}))
        meta_by_first = {s.order[0]: s for s in graph.composition.streams}
        pitch = self.theme["pitch"]
        em = self.theme["pt"]
        diagnostics = []
        for stream in plan["streams"]:
            if stream["role"] != "body":
                continue
            keys = stream["frames"]
            first = int(keys[0][1:])
            meta = meta_by_first.get(first)
            if meta is None or meta.style not in ("plain", "indented"):
                continue
            scan_blocks = []
            trial_blocks = []
            for k in keys:
                if k not in frames:
                    continue
                x, y, r, b = [max(0, round(v * 1.5)) for v in frames[k]]
                s_crop = scan_gray[y:b, x:r]
                t_crop = trial_gray[y:b, x:r]
                if not s_crop.size or not t_crop.size:
                    continue
                try:
                    sb = ParagraphOptics.measure_block(s_crop, 1.5, pitch)
                except ValueError:
                    continue
                try:
                    tb = ParagraphOptics.measure_block(t_crop, 1.5, pitch)
                except ValueError:
                    tb = None
                scan_blocks.append(sb)
                trial_blocks.append(tb)
            first_row_id = stream["paragraphs"][0][0] if stream["paragraphs"] else None
            diagnostics.extend(
                diagnose_stream_optics(
                    scan_blocks,
                    trial_blocks,
                    stream_first=first,
                    stream_style=meta.style,
                    stream_starts=meta.starts,
                    first_row_id=first_row_id,
                    declared_paragraphs=len(stream["paragraphs"]),
                    em_pt=em,
                )
            )
        return diagnostics

    def refit(self, defect, width=None, first=None, style=None, order=None, starts=None):
        if not self.current or self.current != self.viewed:
            raise ValueError("inspect first")
        plan = deepcopy(self.state["current"])
        if width:
            plan["width"] = width
        if style or order is not None or starts is not None:
            stream = next((s for s in plan["streams"] if s["order"][0] == first), None)
            if stream is None:
                raise ValueError("specify the first region of a stream")
            if style:
                stream["style"] = style
            if order is not None:
                stream["order"] = order
            if starts is not None:
                stream["starts"] = starts
        if first is not None and width and width != self.state["current"]["width"]:
            raise ValueError("change global width separately from a local edit")
        scope = {first} if first is not None else None
        return {"diagnosis": defect, **self.render_graph(plan, self.state["fit_used"], scope=scope)}

    def tools(self, remaining):
        if self.current and self.viewed != self.current and not self.pending:
            allowed = {"inspect"}
        elif self.current:
            allowed = {"finish"}
            if remaining >= 3:
                allowed.add("refit")
                if read(self.current / "graph.json")["formulas"]:
                    allowed.add("correct")
                if not self.state.get("fit_used"):
                    allowed.add("fit")
                allowed.add("compose")
        else:
            allowed = {"measure"} if len(self.colors) < len(self.rows) else {"compose"}
        if (
            remaining >= 5
            and not any(d == self.current for d, _ in self.crops)
            and allowed != {"inspect"}
        ):
            allowed.add("crop")
        if (
            "formula_drafts" not in self.state
            and any(r[2] == "display_formula" for r in self.rows)
            and "compose" in allowed
        ):
            allowed.add("recognize")
        if self.arm == "C":
            allowed.discard("refit")
            if not (self.state.get("current", {}).get("grid") or "").startswith("auto:"):
                allowed.discard("fit")
            if self.current and "compose" in allowed:
                allowed.add("regrid")
        return [t for t in designer_tools(self.arm) if t["function"]["name"] in allowed]

    def inspect(self):
        if not self.current:
            raise ValueError("compose first")
        self.images = sorted(self.current.glob("render-*.png"))
        if len(self.images) != read(self.current / "report.json")["pages"]:
            raise RuntimeError("missing output page")
        self.pending = self.current
        result = {
            "images_after_scan": "all current pages in PDF order",
            "inspected": self.current.name,
        }
        formulas = read(self.current / "graph.json")["formulas"]
        if formulas:
            result["explicit_matrix_columns_per_row"] = {
                i: counts for i, latex in formulas.items() if (counts := matrix_columns(latex))
            }
            if read(self.current / "report.json")["pages"] == 1:
                from .ownership import overhang_neighbors

                overhang = overhang_neighbors(self.current, {int(k) for k in formulas})
                if overhang:
                    result["formula_overhang_into_neighbors"] = [
                        {"neighbor_region": nid, "overhang_pixels": px}
                        for nid, px in sorted(overhang.items())
                    ]
        elif self.viewed and self.viewed != self.current:
            self.images.append(self.viewed / "render-000.png")
            result["last_image_for_comparison_only"] = self.viewed.name + " page 1 before edit"
        return result

    def delivered(self):
        if self.pending:
            self.viewed = self.pending
            self.pending = None
            self.state["inspection_required"] = False
            self.state["inspected_trials"].append(self.viewed.name)

    def finish(self, trial, faithful, defects):
        if not self.current or self.current != self.viewed:
            raise ValueError("inspect latest trial first")
        if type(faithful) != bool or not isinstance(defects, list):
            raise ValueError("invalid verdict")
        if trial not in self.state["inspected_trials"]:
            raise ValueError("unseen trial")
        self.selected = trial
        self.done = True
        return {
            "trial": trial,
            "faithful": faithful,
            "defects": defects,
            "consistent_positive": faithful and not defects,
        }

    def dispatch(self, raw, allowed):
        calls = json.loads(raw)
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            raise ValueError("one function call required")
        name = calls[0]["name"]
        try:
            args = json.loads(calls[0]["arguments"])
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"malformed tool arguments JSON ({exc.msg}); emit exactly ONE valid JSON object"
            ) from exc
        if name not in {t["function"]["name"] for t in allowed}:
            raise ValueError("unknown tool")
        return {"tool": name, "result": getattr(self, name)(**args)}


def run(d, cfg, budget, arm="A"):
    agent = Studio(d, arm)
    turns = d / "turns"
    turns.mkdir(mode=0o700)
    history = agent.state["log"]
    with record_model_calls(turns) as ledger:
        try:
            for turn in range(1, budget + 1):
                agent.state["remaining_calls"] = budget - turn + 1
                allowed = agent.tools(budget - turn + 1)
                if agent.pending:
                    agent.state["inspection_required"] = False
                    agent.state["awaiting_verdict"] = agent.pending.name
                else:
                    agent.state.pop("awaiting_verdict", None)
                raw = call_mllm_vision(
                    designer_prompt(agent.state, arm),
                    [agent.scan, *agent.images],
                    cfg,
                    tools=allowed,
                    lossless=True,
                    max_tokens=2400,
                )
                if raw:
                    agent.delivered()
                    agent.images = []
                if not raw and ledger[-1]["status"]["outcome"] != "truncated":
                    raise RuntimeError("live vision unavailable")
                try:
                    if not raw:
                        raise ValueError("truncated at 2400 tokens, incomplete call discarded")
                    event = agent.dispatch(raw, allowed)
                except ValidationError as exc:
                    event = {"error": str(exc)[:450]}
                except (TypeError, KeyError, ValueError) as exc:
                    event = {"error": str(exc)[:450]}
                history.append(event)
                write(turns / f"{turn:02}.json", event)
                print(
                    d.name,
                    turn,
                    event.get("tool", event.get("error", "")[:100]),
                    agent.state.get("trial"),
                    flush=True,
                )
                if agent.done:
                    break
        finally:
            write(d / "ledger.json", ledger)
            write(
                d / "status.json",
                {
                    "completed": agent.done,
                    "selected": agent.selected,
                    "last": agent.current and agent.current.name,
                    "inspected": agent.viewed and agent.viewed.name,
                    "accepted": False,
                    "reason": "research trial only"
                    if agent.done
                    else "budget exhausted or aborted",
                },
            )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "prepare":
        prepare(root, Path(sys.argv[3]))
    else:
        cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
        with record_model_calls(root / "probe") as calls:
            result = verified_vision(cfg)
        write(root / "probe/ledger.json", calls)
        if not result["vision_verified"]:
            raise RuntimeError("vision unavailable")
        failures = []
        for i in range(len(read(root / "split.json"))):
            run(root / str(i), cfg, int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "A")
            if not read(root / str(i) / "status.json")["completed"]:
                failures.append(i)
        if failures:
            raise SystemExit(f"No decision within budget on {failures}")
