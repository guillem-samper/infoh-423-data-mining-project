"""Display association rules and an interactive product recommendation basket.

Functions: load_manifest, format_run, prepare_catalogue, find_catalogue_matches,
get_catalogue_stamps, clear_recommendations, start_recommendations, format_evidence,
render_glossary, load_rules, render_rules, poll_recommendations,
render_recommendation_result, render_recommender, run_dashboard.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Timer

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dagster_data_mining.defs.product_associations.pipeline import ROOT
from dagster_data_mining.defs.product_associations.service import filter_direct_ancestor_rules, list_rule_runs, load_catalogue
from dagster_data_mining.load_config import settings


basket_search = components.declare_component("basket_search", path=str(Path(__file__).with_name("basket_search")))
LEVELS = {"L0": "Product", "L1": "Concept", "L2": "Category", "cross": "Cross-level"}
MEASURES = {
    "a": ("Co-purchase baskets", "Training baskets containing both items."),
    "users": ("Customers", "Distinct customers who bought both items."),
    "support": ("Support", "Share of training baskets containing both items."),
    "confidence": ("Directional confidence", "Share of antecedent baskets also containing the consequent."),
    "lift": ("Lift", "Co-purchase relative to the expectation under independence."),
    "is_cosine": ("IS / cosine", "Co-purchases divided by the geometric mean of the item basket counts."),
    "is_shrunk": ("Shrunk IS", "IS adjusted to reduce the influence of small counts."),
    "all_conf": ("All-confidence", "The smaller of the two directional confidences."),
    "odds_ratio": ("Odds ratio", "Unstratified association odds ratio, with a correction for zero cells."),
    "or_ci_low": ("Odds ratio CI lower", "Lower 95% confidence bound for the odds ratio."),
    "or_ci_high": ("Odds ratio CI upper", "Upper 95% confidence bound for the odds ratio."),
    "mh_or": ("Stratified odds ratio", "Common odds ratio adjusted for pickup point and week."),
    "mh_ci_low": ("Stratified odds CI lower", "Lower 95% confidence bound for the stratified odds ratio."),
    "mh_ci_high": ("Stratified odds CI upper", "Upper 95% confidence bound for the stratified odds ratio."),
    "phi_sign": ("Association sign", "Sign of the association: positive, zero or negative."),
    "excess_baskets": ("Excess baskets", "Co-purchase baskets above the independence expectation."),
    "lift_adj": ("Size-adjusted lift", "Lift relative to expectations within basket-size groups."),
    "lift_adj_lcb": ("Size-adjusted lift CI lower", "Lower confidence bound for size-adjusted lift."),
    "lift_adj_ucb": ("Size-adjusted lift CI upper", "Upper confidence bound for size-adjusted lift."),
    "retention": ("Validation retention", "Validation lift excess divided by tuning-training lift excess; undefined when not comparable."),
    "q_greater": ("Positive-association q-value", "BH-adjusted one-sided hypergeometric p-value."),
    "q_fisher": ("Fisher q-value", "BH-adjusted two-sided Fisher p-value."),
    "mh_q": ("Stratified q-value", "BH-adjusted stratified association p-value."),
    "rank_strength": ("Strength percentile", "Within-level percentile of shrunk IS before interesting-rule filtering."),
    "rank_stability": ("Stability percentile", "Within-level percentile of validation retention before filtering."),
    "rank_materiality": ("Materiality percentile", "Within-level percentile of excess baskets before filtering."),
    "rank_balance": ("Balance percentile", "Within-level percentile of all-confidence before filtering."),
    "rank_significance": ("Significance percentile", "Within-level percentile of the one-sided significance component before filtering."),
    "cosine": ("Cosine similarity", "Co-purchases divided by the geometric mean of the item basket counts."),
}
PERCENTILES = ["rank_strength", "rank_stability", "rank_materiality", "rank_balance", "rank_significance"]
RULE_MEASURES = ["a", "users", "support", "confidence", "lift", "is_cosine", "is_shrunk", "all_conf", "odds_ratio", "or_ci_low", "or_ci_high", "mh_or", "mh_ci_low", "mh_ci_high", "phi_sign", "excess_baskets", "lift_adj", "lift_adj_lcb", "lift_adj_ucb", "retention", "q_greater", "q_fisher", "mh_q"]
HIDDEN_INTERVAL_AND_ADJUSTED_MEASURES = {"or_ci_low", "or_ci_high", "mh_or", "mh_ci_low", "mh_ci_high", "lift_adj", "lift_adj_lcb", "lift_adj_ucb", "q_greater", "q_fisher", "mh_q"}


# -------------------------------------------------------------------------------------- Run and catalogue


def load_manifest(path: Path) -> dict:
    """Read a run manifest.

    Args: path: Mining run directory.
    Process: Parse the JSON manifest.
    Returns: Manifest dictionary.
    """
    with (path / "manifest.json").open(encoding="utf-8") as source:
        return json.load(source)


def format_run(path: Path) -> str:
    """Format a mining run for display.

    Args: path: Mining run directory.
    Process: Format its creation time and training interval.
    Returns: Human-readable run label.
    """
    manifest = load_manifest(path)
    windows = manifest["configuration"]["windows"]
    created = pd.to_datetime(manifest.get("created_utc"), utc=True, errors="coerce")
    created_label = created.strftime("%d %b %Y, %H:%M UTC") if pd.notna(created) else path.name
    start = pd.Timestamp(windows["final_start"]).strftime("%d %b %Y")
    end = pd.Timestamp(windows["final_end"]).strftime("%d %b %Y")
    return f"{created_label} | Training: {start} - {end} | {path.name[-8:]}"


@st.cache_resource(show_spinner=False, max_entries=3)
def prepare_catalogue(rule_dir: str, stamps: tuple) -> tuple[list[dict], dict[str, dict]]:
    """Prepare search records for a frozen catalogue.

    Args: rule_dir: Mining run directory; stamps: catalogue version.
    Process: Cache typed labels and normalized name and EAN text.
    Returns: Search records and a typed-identifier lookup.
    """
    catalogue = load_catalogue(Path(rule_dir))
    result = []
    for row in catalogue.itertuples(index=False):
        kind, identifier, name = str(row.item_type), str(row.item), str(row.name)
        label = f"{name}  (product: {identifier})" if kind == "product" else f"{name}  (concept)"
        result.append({"id": f"{kind}:{identifier}", "kind": kind, "label": label, "search": f"{name} {identifier}".casefold()})
    return result, {item["id"]: item for item in result}


def find_catalogue_matches(catalogue: list[dict], query: str, selected: list[str], limit: int = 40) -> list[dict]:
    """Find matching catalogue entries.

    Args: catalogue: Search records; query: text; selected: basket IDs; limit: result cap.
    Process: Match names or identifiers case-insensitively and omit selected items.
    Returns: At most limit display records.
    """
    query = query.strip().casefold()
    if not query:
        return []
    excluded = set(selected)
    result = []
    for item in catalogue:
        if item["id"] not in excluded and query in item["search"]:
            result.append({key: item[key] for key in ("id", "kind", "label")})
            if len(result) == limit:
                break
    return result


def get_catalogue_stamps(rule_dir: Path) -> tuple:
    """Identify the input versions used by a run's catalogue.

    Args: rule_dir: Selected mining run.
    Process: Inspect the frozen catalogue or legacy reconstruction inputs.
    Returns: Modification times and file sizes.
    """
    catalogue = rule_dir / "catalogue.parquet"
    paths = [catalogue] if catalogue.is_file() else [settings.paths.customer_path, settings.paths.product_reference_path, settings.paths.snapshot_path]
    return tuple((path.stat().st_mtime_ns, path.stat().st_size) for path in paths)


# -------------------------------------------------------------------------------------- Worker lifecycle


def clear_recommendations() -> None:
    """Clear the current recommendation request.

    Args: None.
    Process: Terminate the worker and remove temporary files and results.
    Returns: None.
    """
    worker = st.session_state.pop("recommendation_worker", None)
    if worker:
        worker["timer"].cancel()
        process = worker["process"]
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
        shutil.rmtree(worker["directory"], ignore_errors=True)
    st.session_state.pop("recommendation_result", None)
    st.session_state.pop("recommendation_signature", None)


def start_recommendations(rule_dir: Path, items: list[str], source: str, output_type: str, backfill: bool, signature: tuple) -> None:
    """Start one bounded recommendation worker.

    Args: rule_dir: Run; items: basket IDs; source: ranking; output_type: type;
        backfill: fill policy; signature: request identity.
    Process: Cancel prior work and launch one isolated, time-limited worker.
    Returns: None.
    """
    clear_recommendations()
    directory = Path(tempfile.mkdtemp(prefix="pbt-recommend-"))
    request = {"rule_dir": str(rule_dir), "inputs": [item.split(":", 1) for item in items], "source": source, "output_type": output_type, "backfill": backfill}
    try:
        with (directory / "error.txt").open("w", encoding="utf-8") as errors:
            process = subprocess.Popen([sys.executable, "-m", "dagster_data_mining.defs.product_associations.recommendation_worker", json.dumps(request), str(directory / "result.pkl")], stdout=subprocess.DEVNULL, stderr=errors)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise

    def expire_worker() -> None:
        """Expire the current worker.

        Args: None.
        Process: Terminate abandoned work and remove temporary artifacts.
        Returns: None.
        """
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait()
        shutil.rmtree(directory, ignore_errors=True)

    timer = Timer(90, expire_worker)
    timer.daemon = True
    timer.start()
    st.session_state["recommendation_worker"] = {"process": process, "directory": directory, "timer": timer}
    st.session_state["recommendation_signature"] = signature


# -------------------------------------------------------------------------------------- Evidence presentation


def format_evidence(table: pd.DataFrame, catalogue: pd.DataFrame, mode: str, recommendation: bool = False) -> pd.DataFrame:
    """Format rule or recommendation evidence for display.

    Args: table: Evidence; catalogue: item metadata; mode: ranking; recommendation: view type.
    Process: Resolve names and parents, then select and label ordered fields.
    Returns: Display-ready evidence table.
    """
    frame = table.copy()
    lookup = {(str(row.item_type), str(row.item)): (str(row.name), row.parent) for row in catalogue.itertuples(index=False)}
    for side in ("antecedent", "consequent"):
        identifiers = frame.get(side, pd.Series(None, index=frame.index, dtype="object"))
        kinds = frame.get(f"{side}_type", pd.Series(None, index=frame.index, dtype="object"))
        metadata = [lookup.get((str(kind), str(item)), (item, None)) for kind, item in zip(kinds, identifiers, strict=True)]
        names = frame.get(f"{side}_name", pd.Series(None, index=frame.index, dtype="object")).copy()
        names = names.where(names.notna(), pd.Series([item[0] for item in metadata], index=frame.index))
        parent = frame.get(f"{side}_parent", pd.Series(None, index=frame.index, dtype="object")).copy()
        frame[f"{side}_parent"] = parent.where(parent.notna(), pd.Series([item[1] for item in metadata], index=frame.index))
        frame[f"{side}_display"] = [f"{name} (EAN: {identifier})" if kind == "product" and pd.notna(identifier) else (name if pd.notna(name) else "") for name, kind, identifier in zip(names, kinds, identifiers, strict=True)]
    frame["rule_display"] = [f"{left} → {right}" if left and right else "" for left, right in zip(frame["antecedent_display"], frame["consequent_display"], strict=True)]
    if recommendation:
        result = pd.DataFrame({"Rank": frame["rank"], "Rank score": frame["score"], "Suggested item": frame["consequent_display"]}, index=frame.index)
        if mode != "cosine":
            result["Rule"] = frame["rule_display"]
    else:
        result = pd.DataFrame({"Taxonomy level": frame["level"].map(LEVELS).fillna(frame["level"]), "Rule": frame["rule_display"], "Rank": frame["rank"], "Rank score": frame["score"]}, index=frame.index)
    for side in ("antecedent", "consequent"):
        result[f"{side.title()} level"] = frame.get(f"{side}_type", pd.Series(None, index=frame.index, dtype="object")).str.title()
    for side in ("antecedent", "consequent"):
        result[f"{side.title()} parent"] = frame[f"{side}_parent"]
    if recommendation:
        for side in ("antecedent", "consequent"):
            kinds = frame.get(f"{side}_type", pd.Series(None, index=frame.index, dtype="object"))
            identifiers = frame.get(side, pd.Series(None, index=frame.index, dtype="object"))
            result[f"{side.title()} EAN"] = identifiers.where(kinds.eq("product"))
    if recommendation and mode == "interesting":
        excluded = HIDDEN_INTERVAL_AND_ADJUSTED_MEASURES | {"is_shrunk", "excess_baskets"}
        columns = [column for column in RULE_MEASURES if column not in excluded] + PERCENTILES
    elif not recommendation:
        columns = [column for column in RULE_MEASURES if column not in HIDDEN_INTERVAL_AND_ADJUSTED_MEASURES] + (PERCENTILES if mode == "interesting" else [])
    else:
        columns = ["confidence"] if mode == "rule" else ["cosine"]
    for column in columns:
        if column in frame:
            result[MEASURES[column][0]] = frame[column]
    return result.reset_index(drop=True)


def render_glossary(columns: list[str], mode: str) -> None:
    """Display definitions for visible fields.

    Args: columns: Display field names; mode: ranking method.
    Process: Render applicable definitions in an expander.
    Returns: None.
    """
    definitions = {label: description for label, description in MEASURES.values()}
    definitions.update({"Taxonomy level": "The level of the pair; cross-level combines a product and a concept.", "Rule": "The antecedent and consequent, with EANs for products.", "Rank": "Position within the displayed ranking.", "Rank score": {"interesting": "Weighted within-level percentile score for interestingness.", "rule": "Directional confidence; blank for popularity backfill.", "cosine": "Item-item cosine similarity; blank for popularity backfill."}[mode], "Suggested item": "Recommended product or concept; product EANs are included.", "Antecedent level": "Taxonomy level of the input item.", "Consequent level": "Taxonomy level of the suggested item.", "Antecedent parent": "Product concept or concept category for the antecedent.", "Consequent parent": "Product concept or concept category for the consequent.", "Antecedent EAN": "EAN of the input item when it is a product.", "Consequent EAN": "EAN of the suggestion when it is a product."})
    with st.expander("Field glossary"):
        for column in columns:
            if column in definitions:
                st.markdown(f"**{column}**: {definitions[column]}")


@st.cache_data(show_spinner=False, max_entries=4)
def load_rules(rule_dir: str, name: str, stamps: tuple) -> pd.DataFrame:
    """Load a ranked rule table.

    Args: rule_dir: Run directory; name: table name; stamps: file version.
    Process: Filter direct ancestors and rank within each taxonomy level.
    Returns: Cached rule table.
    """
    path = Path(rule_dir)
    rules = filter_direct_ancestor_rules(pd.read_parquet(path / f"{name}.parquet"), load_catalogue(path))
    rules = rules.sort_values(["level", "score", "antecedent", "consequent"], ascending=[True, False, True, True], kind="stable").copy()
    rules["rank"] = rules.groupby("level", sort=False).cumcount() + 1
    return rules


def render_rules(rule_dir: Path) -> None:
    """Display the association-rule browser.

    Args: rule_dir: Selected mining run.
    Process: Filter by level or search and show key measures and glossary.
    Returns: None.
    """
    st.header("Association rules")
    choice = st.radio("Rule set", ["Purchase likelihood", "Interesting rules"], horizontal=True)
    name = "full_rules" if choice == "Purchase likelihood" else "interesting_rules"
    mode = "rule" if name == "full_rules" else "interesting"
    path = rule_dir / f"{name}.parquet"
    catalogue = load_catalogue(rule_dir)
    table = load_rules(str(rule_dir), name, (path.stat().st_mtime_ns, path.stat().st_size, get_catalogue_stamps(rule_dir)))
    available = [label for level, label in LEVELS.items() if level in set(table["level"])]
    levels = st.multiselect("Taxonomy level", available, default=available)
    table = table.loc[table["level"].map(LEVELS).isin(levels)]
    query = st.text_input("Search by item name or EAN").strip()
    if query:
        mask = pd.Series(False, index=table.index)
        for column in ("antecedent", "consequent", "antecedent_name", "consequent_name"):
            if column in table:
                mask |= table[column].astype(str).str.contains(query, case=False, regex=False)
        table = table.loc[mask]
    page_count = max(1, (len(table) + 249) // 250)
    st.caption(f"{len(table):,} matching rules. Ranks are within each taxonomy level.")
    page = st.number_input("Page", min_value=1, max_value=page_count, value=1, step=1) if page_count > 1 else 1
    st.caption(f"Page {page} of {page_count}")
    display = format_evidence(table.iloc[(page - 1) * 250:page * 250], catalogue, mode)
    st.dataframe(display, hide_index=True, width="stretch")
    render_glossary(list(display.columns), mode)


@st.fragment(run_every=0.5)
def poll_recommendations() -> None:
    """Poll an active recommendation worker.

    Args: None.
    Process: Wait for completion, retain results or errors, and refresh the page.
    Returns: None.
    """
    worker = st.session_state.get("recommendation_worker")
    if worker:
        status = worker["process"].poll()
        if status is None:
            st.info("Generating recommendations...")
            return
        directory = worker["directory"]
        if status != 0 or not (directory / "result.pkl").is_file():
            error = (directory / "error.txt").read_text(encoding="utf-8", errors="replace") if (directory / "error.txt").is_file() else "The request timed out or was cancelled."
            clear_recommendations()
            st.session_state["recommendation_error"] = error[-1000:]
            st.rerun()
        result = pd.read_pickle(directory / "result.pkl")
        signature = st.session_state.get("recommendation_signature")
        clear_recommendations()
        st.session_state["recommendation_result"] = result
        st.session_state["recommendation_signature"] = signature
        st.rerun()


def render_recommendation_result(catalogue: pd.DataFrame, source: str) -> None:
    """Display a completed recommendation table.

    Args: catalogue: Item metadata; source: ranking method.
    Process: Format the first ten rows, highlight backfill and show the glossary.
    Returns: None.
    """
    error = st.session_state.pop("recommendation_error", None)
    if error:
        st.error(f"Recommendation generation failed: {error}")
    table = st.session_state.get("recommendation_result")
    if table is None:
        return
    if table.empty:
        st.info("No recommendations for this selection.")
        return
    table = table.head(10).reset_index(drop=True)
    display = format_evidence(table, catalogue, source, recommendation=True)
    backfilled = table["source"].eq("backfill").tolist()
    styled = display.style.apply(lambda row: ["background-color: #fff1d6" if backfilled[row.name] else "" for _ in row], axis=1)
    st.dataframe(styled, hide_index=True, width="stretch")
    if any(backfilled):
        st.caption("Highlighted rows are popularity backfill from training; they are not stock verified.")
    render_glossary(list(display.columns), source)


def render_recommender(rule_dir: Path) -> None:
    """Display a virtual basket and recommendation controls.

    Args: rule_dir: Selected mining run.
    Process: Handle search and settings, cancel stale work, and show results.
    Returns: None.
    """
    st.header("Recommender")
    st.write("Build your virtual basket: type or select your preferred products and concepts by name or product EAN.")
    catalogue_frame = load_catalogue(rule_dir)
    catalogue, labels = prepare_catalogue(str(rule_dir), get_catalogue_stamps(rule_dir))
    basket_key = f"basket_items_{rule_dir.name}"
    query_key = f"basket_query_{rule_dir.name}"
    items = st.session_state.setdefault(basket_key, [])
    query = st.session_state.setdefault(query_key, "")
    selected = [{key: labels[item][key] for key in ("id", "kind", "label")} for item in items if item in labels]
    event = basket_search(query=query, options=find_catalogue_matches(catalogue, query, items), selected=selected, key=f"basket_search_{rule_dir.name}", default=None)
    if event and event.get("sequence") != st.session_state.get("basket_event"):
        st.session_state["basket_event"] = event.get("sequence")
        clear_recommendations()
        st.session_state[query_key] = event.get("query", "")
        item = event.get("value")
        if event.get("type") == "add" and item in labels and item not in items and len(items) < 10:
            st.session_state[basket_key] = [*items, item]
        elif event.get("type") == "remove":
            st.session_state[basket_key] = [existing for existing in items if existing != item]
        st.rerun()
    if len(items) >= 10:
        st.caption("Basket limit reached: 10 items.")
    intent = st.radio("Recommendation", ["Most likely purchase", "Most interesting suggestion"], horizontal=True)
    source = "interesting"
    if intent == "Most likely purchase":
        method = st.radio("Method", ["Association rules", "Item-item cosine"], horizontal=True)
        source = "rule" if method == "Association rules" else "cosine"
    output_type = st.radio("Suggestions", ["Product", "Concept"], horizontal=True).lower()
    backfill = st.checkbox("Use popularity backfill", value=True, disabled=source == "interesting", help="Popularity is based on the selected run's training baskets and is not stock verified.") if source != "interesting" else False
    if source != "interesting":
        st.caption("Popularity backfill uses the selected run's training baskets; current stock is unavailable.")
    signature = (str(rule_dir), tuple(sorted(items)), source, output_type, backfill)
    if st.session_state.get("recommendation_signature") not in (None, signature):
        clear_recommendations()
    if st.button("Generate recommendations", type="primary", disabled=not items):
        start_recommendations(rule_dir, items, source, output_type, backfill, signature)
    if st.session_state.get("recommendation_worker"):
        poll_recommendations()
    else:
        render_recommendation_result(catalogue_frame, source)


# -------------------------------------------------------------------------------------- Application


def run_dashboard() -> None:
    """Run the product-association dashboard.

    Args: None.
    Process: Select a mining run and render the requested view.
    Returns: None.
    """
    st.set_page_config(page_title="Products bought together", layout="wide")
    st.markdown("<style>[data-testid='stMainBlockContainer'] {padding-top: 2rem;} h1 {font-size: 1.9rem !important;} h2 {font-size: 1.4rem !important;}</style>", unsafe_allow_html=True)
    st.title("Products bought together")
    runs = list_rule_runs(ROOT)
    if not runs:
        clear_recommendations()
        st.info("No completed mining run is available. Materialize the mining asset in Dagster first.")
        return
    page = st.segmented_control("View", ["Recommender", "Association rules"], default="Recommender")
    rule_dir = st.selectbox("Mining run", runs, format_func=format_run)
    manifest = load_manifest(rule_dir)
    if not manifest.get("direct_ancestor_rules_excluded"):
        st.warning("Legacy run: direct product-concept ancestor rules are excluded when displayed or recommended. Existing evaluation artifacts reflect the original policy.")
    if not (rule_dir / "catalogue.parquet").exists():
        st.warning("Legacy catalogue reconstructed from current inputs; exact historical provenance cannot be verified.")
    if page == "Association rules":
        clear_recommendations()
        render_rules(rule_dir)
    elif page == "Recommender":
        render_recommender(rule_dir)
    else:
        clear_recommendations()


if __name__ == "__main__":
    run_dashboard()