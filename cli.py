"""
CLI tool for the Earnings Call Question Predictor.

Transcript sources
──────────────────
  local  (default) – load from local files on disk (own_company/ + competitors/)
  cosmos           – load Q1–Q3 2025 transcripts from Azure Cosmos DB

Local data layout (used when --source local):
─────────────────────────────────────────────
data/
  transcripts/
    own_company/
      pep_Q1_2025.pdf    ← own company Q1–Q3 transcripts
      pep_Q2_2025.pdf
      pep_Q3_2025.pdf
    competitors/
      Bunge_Q1_2025.pdf  ← competitor transcripts (any number of companies)
      Bunge_Q2_2025.pdf
      ...
  press_releases/
    pep_Q4_press_release.pdf   ← Q4 2025 press release
  ground_truth/
    pep_Q4_2025.pdf            ← actual Q4 transcript (used for evaluation)

Supported file formats: .txt  .md  .pdf  .docx

Usage examples:

  # Step 1: Create the Azure AI Search index
  python cli.py create-index

  # Step 2a: Ingest transcripts from Cosmos DB (recommended)
  python cli.py ingest-transcripts --source cosmos

  # Step 2b: Ingest all transcripts from local files (default)
  python cli.py ingest-transcripts --source local

  # Step 3: Ingest only own-company transcripts from Cosmos
  python cli.py ingest-transcripts --source cosmos --source-type own_company

  # Step 4: Ingest only competitor transcripts from Cosmos
  python cli.py ingest-transcripts --source cosmos --source-type competitor

  # Step 5: Ingest a press release from a public URL (pep Q4 2025)
  python cli.py ingest-press-release --url \\
      "https://www.businesswire.com/news/home/20260203538624/en/pep-Reports-Fourth-Quarter-and-Full-year-2025-Results-Provides-2026-Guidance" \\
      --quarter Q4 --year 2025

  # Step 6: Ingest a press release from a local file
  python cli.py ingest-press-release data/press_releases/pep_Q4_2025.pdf --quarter Q4 --year 2025

  # Step 7: Predict questions using the press release URL directly
  python cli.py predict --company "pep" --quarter Q4 --year 2025 \\
      --press-release-url "https://www.businesswire.com/news/home/20260203538624/en/pep-Reports-Fourth-Quarter-and-Full-year-2025-Results-Provides-2026-Guidance"

  # Step 8: Predict using a local press release file
  python cli.py predict --company "pep" --quarter Q4 --year 2025 \\
      --press-release data/press_releases/pep_Q4_2025.pdf

  # Step 9: Predict and save results to JSON
  python cli.py predict --company "pep" --quarter Q4 --year 2025 \\
      --press-release-url "https://www.businesswire.com/..." --output predictions.json

  # Step 10: Predict WITH ground-truth evaluation using local transcript file
  python cli.py predict --company "pep" --quarter Q4 --year 2025 \\
      --press-release data/press_releases/pep_Q4_2025.pdf \\
      --ground-truth data/ground_truth/pep_transcript_Q4_2025.pdf \\
      --output predictions.json

  # Step 11: Predict WITH ground-truth evaluation loaded directly from Cosmos DB
  python cli.py predict --company "pep" --quarter Q4 --year 2025 \\
      --press-release data/press_releases/pep_Q4_2025.pdf \\
      --ground-truth-ticker pep --ground-truth-quarter Q4 --ground-truth-year 2025 \\
      --output predictions.json
"""
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

from config.settings import get_settings, Settings

app = typer.Typer(
    name="earnings-predictor",
    help="Agentic RAG – Earnings Call Question Predictor CLI",
    add_completion=False,
)
console = Console()

logging.basicConfig(level=logging.WARNING)  # keep CLI output clean


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------
@app.command("create-index")
def create_index():
    """Create or update the Azure AI Search index schema."""
    from retrieval.azure_search import AzureSearchClient

    console.print("[bold cyan]Creating Azure AI Search index...[/bold cyan]")
    try:
        client = AzureSearchClient()
        client.create_or_update_index()
        console.print(f"[bold green]✓ Index '{client._index_name}' created/updated.[/bold green]")
    except Exception as exc:
        console.print(f"[bold red]✗ Failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Transcript ingestion
# ---------------------------------------------------------------------------
@app.command("ingest-transcripts")
def ingest_transcripts(
    source: str = typer.Option(
        "cosmos", "--source",
        help="Where to load transcripts from: 'cosmos' (Cosmos DB) or 'local' (local files).",
    ),
    transcripts_dir: Optional[Path] = typer.Option(
        None, "--transcripts-dir", "-d",
        help="[local only] Root directory with 'own_company/' and 'competitors/' subfolders. "
             "Defaults to the TRANSCRIPTS_DIR setting in your .env file.",
    ),
    source_type: Optional[str] = typer.Option(
        None, "--source-type", "-s",
        help="Filter: 'own_company' | 'competitor' | leave blank for all",
    ),
    company: Optional[str] = typer.Option(None, "--company", "-c", help="Company name filter (local only)"),
    quarter: Optional[str] = typer.Option(None, "--quarter", "-q", help="Quarter filter, e.g. Q1"),
    year: Optional[int] = typer.Option(None, "--year", "-y", help="Year filter, e.g. 2025"),
    no_qa: bool = typer.Option(False, "--no-qa", help="Skip Q&A pair extraction"),
):
    """Load Q1–Q3 2025 transcripts from Cosmos DB or local files, embed, and index into Azure AI Search."""
    from ingestion.embedder import DocumentEmbedder

    source = source.lower().strip()
    if source not in ("cosmos", "local"):
        console.print("[bold red]✗ --source must be 'cosmos' or 'local'[/bold red]")
        raise typer.Exit(code=1)

    embedder = DocumentEmbedder()

    if source == "cosmos":
        from ingestion.cosmos_loader import CosmosTranscriptLoader

        console.print("[bold cyan]Loading Q1–Q3 2025 transcripts from Cosmos DB...[/bold cyan]")
        try:
            loader = CosmosTranscriptLoader()
            year_str = str(year) if year else "2025"

            if source_type == "own_company":
                docs = loader.load_own_company(year=year_str)
            elif source_type == "competitor":
                docs = loader.load_competitors(year=year_str)
            else:
                docs = loader.load_historical(year=year_str)

            if not docs:
                console.print("[yellow]No transcripts found in Cosmos DB with the given filters.[/yellow]")
                return

            console.print(f"[green]Loaded {len(docs)} transcript(s) from Cosmos DB.[/green]")
            for d in docs:
                console.print(
                    f"  • {d.metadata.get('ticker')} "
                    f"{d.metadata.get('quarter')} {d.metadata.get('year')} / "
                    f"{d.metadata.get('source_type')}"
                )

            with console.status("[bold cyan]Embedding and indexing transcript chunks...[/bold cyan]"):
                chunks = embedder.embed_and_index_transcripts(docs)

            qa_pairs = 0
            if not no_qa:
                with console.status("[bold cyan]Extracting and indexing Q&A pairs...[/bold cyan]"):
                    all_pairs = []
                    for doc in docs:
                        all_pairs.extend(loader.extract_qa_pairs(doc))
                    if all_pairs:
                        qa_pairs = embedder.embed_qa_pairs(all_pairs)

            console.print(
                Panel(
                    f"[bold green]✓ Cosmos DB ingestion complete[/bold green]\n"
                    f"  Transcripts loaded : {len(docs)}\n"
                    f"  Chunks indexed     : {chunks}\n"
                    f"  Q&A pairs indexed  : {qa_pairs}",
                    title="Ingestion Summary",
                )
            )

        except Exception as exc:
            console.print(f"[bold red]✗ Cosmos DB ingestion failed: {exc}[/bold red]")
            raise typer.Exit(code=1)

    else:
        # ── Local file ingestion ────────────────────────────────────────
        from ingestion.local_transcript_loader import LocalTranscriptLoader

        console.print("[bold cyan]Loading transcripts from local files...[/bold cyan]")
        try:
            loader = LocalTranscriptLoader(transcripts_dir=transcripts_dir)
            if quarter and year:
                docs = loader.load_by_quarter(quarter=quarter, year=year, source_type=source_type)
            elif source_type == "own_company":
                docs = loader.load_own_company(company)
            elif source_type == "competitor":
                docs = loader.load_competitors()
            else:
                docs = loader.load_all()

            if not docs:
                console.print("[yellow]No transcripts found with the given filters.[/yellow]")
                return

            console.print(f"[green]Found {len(docs)} transcript file(s).[/green]")
            for d in docs:
                console.print(
                    f"  • {d.metadata.get('filename')} "
                    f"({d.metadata.get('company_name')} "
                    f"{d.metadata.get('quarter')} {d.metadata.get('year')} / "
                    f"{d.metadata.get('source_type')})"
                )

            with console.status("[bold cyan]Embedding and indexing transcript chunks...[/bold cyan]"):
                chunks = embedder.embed_and_index_transcripts(docs)

            qa_pairs = 0
            if not no_qa:
                with console.status("[bold cyan]Extracting and indexing Q&A pairs...[/bold cyan]"):
                    all_pairs = []
                    for doc in docs:
                        all_pairs.extend(loader.extract_qa_pairs(doc))
                    if all_pairs:
                        qa_pairs = embedder.embed_qa_pairs(all_pairs)

            console.print(
                Panel(
                    f"[bold green]✓ Local ingestion complete[/bold green]\n"
                    f"  Transcripts loaded : {len(docs)}\n"
                    f"  Chunks indexed     : {chunks}\n"
                    f"  Q&A pairs indexed  : {qa_pairs}",
                    title="Ingestion Summary",
                )
            )
        except Exception as exc:
            console.print(f"[bold red]✗ Local ingestion failed: {exc}[/bold red]")
            raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Press release ingestion
# ---------------------------------------------------------------------------
@app.command("ingest-press-release")
def ingest_press_release(
    file_path: Optional[Path] = typer.Argument(
        None,
        help="Path to a local press release file (.txt, .md, .pdf, .docx). "
             "Omit when using --url.",
    ),
    url: Optional[str] = typer.Option(
        None, "--url", "-u",
        help="Public URL of the press release page (e.g. BusinessWire). "
             "Used instead of a local file.",
    ),
    quarter: str = typer.Option(..., "--quarter", "-q", help="Quarter, e.g. Q4"),
    year: int = typer.Option(..., "--year", "-y", help="Year, e.g. 2025"),
):
    """
    Parse and index a press release into Azure AI Search.

    Supply either a local file path or --url (not both).
    """
    from ingestion.press_release_loader import PressReleaseLoader
    from ingestion.embedder import DocumentEmbedder

    if not file_path and not url:
        console.print("[bold red]✗ Provide a file path or --url[/bold red]")
        raise typer.Exit(code=1)
    if file_path and url:
        console.print("[bold red]✗ Provide either a file path or --url, not both[/bold red]")
        raise typer.Exit(code=1)

    pr_loader = PressReleaseLoader()

    try:
        if url:
            console.print(f"[bold cyan]Fetching press release from URL: {url}[/bold cyan]")
            with console.status("[bold cyan]Downloading...[/bold cyan]"):
                doc = pr_loader.load_from_url(url, quarter=quarter, year=year)
            source_label = url
        else:
            if not file_path.exists():
                console.print(f"[bold red]✗ File not found: {file_path}[/bold red]")
                raise typer.Exit(code=1)
            console.print(f"[bold cyan]Ingesting press release from file: {file_path}[/bold cyan]")
            doc = pr_loader.load_from_file(file_path)
            source_label = file_path.name

        embedder = DocumentEmbedder()
        with console.status("[bold cyan]Embedding and indexing...[/bold cyan]"):
            chunks = embedder.embed_and_index_press_release(doc, quarter=quarter, year=year)

        console.print(
            Panel(
                f"[bold green]✓ Press release indexed[/bold green]\n"
                f"  Source  : {source_label}\n"
                f"  Quarter : {quarter} {year}\n"
                f"  Length  : {len(doc.page_content):,} chars\n"
                f"  Chunks  : {chunks}",
                title="Press Release Ingestion",
            )
        )
    except Exception as exc:
        console.print(f"[bold red]✗ Failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Prediction  (with optional evaluate + refine loop)
# ---------------------------------------------------------------------------
@app.command("predict")
def predict(
    company: str = typer.Option(..., "--company", "-c", help="Company name"),
    quarter: str = typer.Option(..., "--quarter", "-q", help="Quarter, e.g. Q4"),
    year: int = typer.Option(..., "--year", "-y", help="Year, e.g. 2025"),
    press_release: Optional[Path] = typer.Option(
        None, "--press-release", "-p", help="Path to local press release file"
    ),
    press_release_url: Optional[str] = typer.Option(
        None, "--press-release-url", "-u",
        help="Public URL of the press release page (e.g. BusinessWire). "
             "Used instead of a local file.",
    ),
    press_release_text: Optional[str] = typer.Option(
        None, "--text", "-t", help="Press release as inline text"
    ),
    ground_truth: Optional[Path] = typer.Option(
        None, "--ground-truth", "-g",
        help="Path to the actual Q4 earnings call transcript (enables evaluation + refinement loop). "
             "Mutually exclusive with --ground-truth-ticker.",
    ),
    ground_truth_ticker: Optional[str] = typer.Option(
        None, "--ground-truth-ticker",
        help="Load ground-truth transcript from Cosmos DB by ticker (e.g. 'pep'). "
             "Use together with --ground-truth-quarter. Mutually exclusive with --ground-truth.",
    ),
    ground_truth_quarter: Optional[str] = typer.Option(
        None, "--ground-truth-quarter",
        help="Quarter to load from Cosmos DB for ground truth, e.g. 'Q4'. "
             "Used together with --ground-truth-ticker.",
    ),
    ground_truth_year: str = typer.Option(
        "2025", "--ground-truth-year",
        help="Year to load from Cosmos DB for ground truth (default: '2025').",
    ),
    max_refinements: int = typer.Option(
        2, "--max-refinements",
        help="Maximum refinement iterations when ground truth is provided",
    ),
    hit_rate_target: float = typer.Option(
        0.70, "--hit-rate-target",
        help="Stop refining when hit rate reaches this fraction (0.0–1.0)",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Save full results to JSON file"
    ),
):
    """
    Run the Agentic RAG pipeline and predict analyst questions.

    Ground truth can be provided in two ways:

    \b
      --ground-truth <file>          Local transcript file (.pdf / .txt / .md / .docx)
      --ground-truth-ticker pep      Load from Cosmos DB (use with --ground-truth-quarter)
        --ground-truth-quarter Q4

    When ground truth is provided the pipeline will also:
      1. Embed both predicted and actual Q4 questions
      2. Compute hit rate, precision, similarity and missed questions
      3. Automatically refine predictions to cover gaps (up to --max-refinements times)
      4. Report final evaluation metrics alongside the predictions
    """
    from agents.graph import run_prediction_pipeline

    # Validate ground-truth options
    if ground_truth and (ground_truth_ticker or ground_truth_quarter):
        console.print(
            "[bold red]✗ --ground-truth cannot be used together with "
            "--ground-truth-ticker / --ground-truth-quarter.[/bold red]"
        )
        raise typer.Exit(code=1)
    if ground_truth_ticker and not ground_truth_quarter:
        console.print(
            "[bold red]✗ --ground-truth-ticker requires --ground-truth-quarter.[/bold red]"
        )
        raise typer.Exit(code=1)
    if ground_truth_quarter and not ground_truth_ticker:
        console.print(
            "[bold red]✗ --ground-truth-quarter requires --ground-truth-ticker.[/bold red]"
        )
        raise typer.Exit(code=1)

    from ingestion.press_release_loader import PressReleaseLoader
    from pathlib import Path as _Path

    settings = get_settings()
    pr_loader = PressReleaseLoader()
    pr_text = press_release_text

    # ── Press release resolution (explicit → settings file → URL → inline) ──
    if press_release:
        if not press_release.exists():
            console.print(f"[bold red]✗ Press release file not found: {press_release}[/bold red]")
            raise typer.Exit(code=1)
        doc = pr_loader.load_from_file(press_release)
        pr_text = doc.page_content

    elif not pr_text:
        # Auto-detect from PRESS_RELEASE_FILE setting
        if settings.PRESS_RELEASE_FILE:
            pr_path = _Path(settings.PRESS_RELEASE_FILE)
            if pr_path.exists():
                console.print(f"[dim]Auto-detected press release: {pr_path}[/dim]")
                press_release = pr_path
                doc = pr_loader.load_from_file(pr_path)
                pr_text = doc.page_content
        # Auto-detect from PRESS_RELEASES_DIR (first matching file)
        if not pr_text and settings.PRESS_RELEASES_DIR:
            pr_dir = _Path(settings.PRESS_RELEASES_DIR)
            if pr_dir.exists():
                candidates = sorted(
                    [f for f in pr_dir.iterdir()
                     if f.suffix.lower() in (".pdf", ".txt", ".md", ".docx")]
                )
                if candidates:
                    pr_path = candidates[0]
                    console.print(f"[dim]Auto-detected press release: {pr_path}[/dim]")
                    press_release = pr_path
                    doc = pr_loader.load_from_file(pr_path)
                    pr_text = doc.page_content

    if press_release_url and not pr_text:
        console.print(f"[bold cyan]Fetching press release from URL...[/bold cyan]")
        try:
            with console.status("[bold cyan]Downloading press release...[/bold cyan]"):
                doc = pr_loader.load_from_url(press_release_url, quarter=quarter, year=year)
            pr_text = doc.page_content
            console.print(f"[green]✓ Fetched {len(pr_text):,} characters from URL.[/green]")
        except Exception as exc:
            console.print(f"[bold red]✗ Failed to fetch press release URL: {exc}[/bold red]")
            raise typer.Exit(code=1)

    if not pr_text:
        console.print(
            "[bold red]✗ No press release found. Provide --press-release, set "
            "PRESS_RELEASE_FILE in .env, or place a PDF in the PRESS_RELEASES_DIR.[/bold red]"
        )
        raise typer.Exit(code=1)

    # ── Ground-truth resolution (explicit → auto-detect from GROUND_TRUTH_DIR) ─
    if ground_truth and not ground_truth.exists():
        console.print(f"[bold red]✗ Ground-truth file not found: {ground_truth}[/bold red]")
        raise typer.Exit(code=1)

    if not ground_truth and not ground_truth_ticker:
        # Auto-discover ground truth for the target company/quarter/year
        gt_dir = _Path(settings.GROUND_TRUTH_DIR)
        if gt_dir.exists():
            # Look for files matching <company>*<quarter>*<year>*
            search_tokens = [company.upper(), quarter.upper(), str(year)]
            candidates = [
                f for f in gt_dir.iterdir()
                if f.suffix.lower() in (".pdf", ".txt", ".md", ".docx")
                and all(t.lower() in f.stem.lower() for t in [quarter.lower(), str(year)])
            ]
            if candidates:
                ground_truth = candidates[0]
                console.print(
                    f"[dim]Auto-detected ground truth: {ground_truth}[/dim]"
                )

    eval_mode = ground_truth is not None or ground_truth_ticker is not None
    node_label = "7 nodes (predict + evaluate + refine)" if eval_mode else "5 nodes"

    pr_source = (
        press_release.name if press_release
        else (press_release_url or "inline text")
    )

    # Build ground-truth label for the summary panel
    if ground_truth:
        gt_label = f"✓ {ground_truth.name} (local file)"
    elif ground_truth_ticker:
        gt_label = f"✓ {ground_truth_ticker} {ground_truth_quarter} {ground_truth_year} (Cosmos DB)"
    else:
        gt_label = "none (predict only)"

    console.print(
        Panel(
            f"Company              : [bold]{company}[/bold]\n"
            f"Quarter              : [bold]{quarter} {year}[/bold]\n"
            f"Press release source : {pr_source}\n"
            f"Press release length : {len(pr_text):,} chars\n"
            f"Ground truth         : [bold]{gt_label}[/bold]\n"
            + (f"Max refinements      : {max_refinements}   Hit-rate target: {hit_rate_target:.0%}" if eval_mode else ""),
            title=f"[bold cyan]Starting Prediction Pipeline ({node_label})[/bold cyan]",
        )
    )

    try:
        status_msg = f"[bold cyan]Running pipeline ({node_label})...[/bold cyan]"
        with console.status(status_msg):
            result = run_prediction_pipeline(
                press_release_text=pr_text,
                company_name=company,
                quarter=quarter,
                year=year,
                ground_truth_path=ground_truth,
                ground_truth_ticker=ground_truth_ticker,
                ground_truth_quarter=ground_truth_quarter,
                ground_truth_year=ground_truth_year,
                max_refinement_iterations=max_refinements,
                hit_rate_target=hit_rate_target,
            )

        questions = result.get("predicted_questions", [])
        analysis = result.get("press_release_analysis", {})
        patterns = result.get("patterns", [])
        node_errors = result.get("node_errors", [])
        eval_results = result.get("evaluation_results")
        eval_history = result.get("evaluation_history", [])

        # Pipeline summary
        summary_lines = [
            f"Key Topics: {', '.join(analysis.get('key_topics', [])[:5])}",
            f"Patterns found: {len(patterns)}",
            f"Historical Q&A retrieved: {result.get('historical_questions_count', 0)}",
            f"Competitor Q&A retrieved: {result.get('competitor_questions_count', 0)}",
        ]
        console.print(Panel("\n".join(summary_lines), title="[cyan]Pipeline Summary[/cyan]"))

        # Evaluation metrics panel (only when ground truth was provided)
        if eval_results:
            _print_eval_panel(eval_results, eval_history, console)

        if node_errors:
            console.print(f"[yellow]⚠ Non-fatal errors: {'; '.join(node_errors)}[/yellow]")

        # Predictions table
        _print_predictions_table(questions, company, quarter, year, console)

        # Save to JSON
        if output:
            with open(output, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False, default=str)
            console.print(f"\n[bold green]✓ Results saved to {output}[/bold green]")

    except Exception as exc:
        console.print(f"[bold red]✗ Pipeline failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Standalone evaluation (compare a saved predictions JSON to ground truth)
# ---------------------------------------------------------------------------
@app.command("evaluate")
def evaluate(
    predictions_file: Path = typer.Argument(
        ..., help="JSON file produced by 'predict --output'"
    ),
    ground_truth: Path = typer.Option(
        ..., "--ground-truth", "-g",
        help="Path to the actual Q4 earnings call transcript",
    ),
    threshold: float = typer.Option(
        0.72, "--threshold",
        help="Cosine-similarity threshold to count a prediction as a hit",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Save evaluation report to JSON file"
    ),
):
    """
    Evaluate a saved predictions JSON against the actual Q4 earnings call
    transcript without running the full pipeline again.

    Useful for: iterating on prompts, comparing different runs, A/B testing.
    """
    from evaluation.evaluator import GroundTruthEvaluator

    if not predictions_file.exists():
        console.print(f"[bold red]✗ Predictions file not found: {predictions_file}[/bold red]")
        raise typer.Exit(code=1)
    if not ground_truth.exists():
        console.print(f"[bold red]✗ Ground-truth file not found: {ground_truth}[/bold red]")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"Predictions : {predictions_file.name}\n"
            f"Ground truth: {ground_truth.name}\n"
            f"Threshold   : {threshold}",
            title="[bold cyan]Standalone Evaluation[/bold cyan]",
        )
    )

    try:
        # Load predictions
        with open(predictions_file, encoding="utf-8") as f:
            saved = json.load(f)
        predicted_questions = saved.get("predicted_questions", [])
        if not predicted_questions:
            console.print("[bold red]✗ No predicted_questions found in the JSON file.[/bold red]")
            raise typer.Exit(code=1)

        console.print(f"[green]Loaded {len(predicted_questions)} predicted questions.[/green]")

        # Load and extract actual questions from ground-truth transcript
        with console.status("[bold cyan]Loading ground-truth transcript...[/bold cyan]"):
            evaluator = GroundTruthEvaluator()
            actual_questions = evaluator.load_ground_truth(ground_truth)

        console.print(f"[green]Extracted {len(actual_questions)} actual analyst questions.[/green]")

        # Run evaluation
        with console.status("[bold cyan]Computing similarity scores...[/bold cyan]"):
            eval_results = evaluator.evaluate(
                predicted_questions=predicted_questions,
                actual_questions=actual_questions,
                similarity_threshold=threshold,
            )

        _print_eval_panel(eval_results, [], console)

        # Detailed missed-questions table
        missed = eval_results.get("missed_questions", [])
        if missed:
            missed_table = Table(
                title="Missed Actual Questions (not covered by any prediction)",
                show_lines=True,
            )
            missed_table.add_column("#", width=4, style="dim")
            missed_table.add_column("Actual Question", min_width=60)
            missed_table.add_column("Best Sim", width=9)
            for i, m in enumerate(missed, 1):
                sim = m.get("best_similarity", 0)
                sim_color = "red" if sim < 0.5 else "yellow"
                missed_table.add_row(
                    str(i),
                    m.get("question", ""),
                    f"[{sim_color}]{sim:.3f}[/{sim_color}]",
                )
            console.print(missed_table)

        # Save report
        if output:
            with open(output, "w", encoding="utf-8") as f:
                json.dump(eval_results, f, indent=2, ensure_ascii=False, default=str)
            console.print(f"\n[bold green]✓ Evaluation report saved to {output}[/bold green]")

    except Exception as exc:
        console.print(f"[bold red]✗ Evaluation failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Shared display helpers
# ---------------------------------------------------------------------------

def _print_eval_panel(eval_results: dict, history: list, console) -> None:
    """Print a rich evaluation metrics panel."""
    hit_rate = eval_results.get("hit_rate", 0)
    precision = eval_results.get("precision", 0)
    avg_sim = eval_results.get("avg_max_similarity", 0)
    mrr = eval_results.get("mrr", 0)
    n_covered = eval_results.get("n_covered", 0)
    n_actual = eval_results.get("n_actual", 0)
    n_missed = eval_results.get("n_missed", 0)
    n_pred = eval_results.get("n_predicted", 0)
    n_iters = len(history)

    hit_color = "green" if hit_rate >= 0.70 else "yellow" if hit_rate >= 0.50 else "red"

    lines = [
        f"[{hit_color}]Hit Rate (Recall)  : {hit_rate:.1%}[/{hit_color}]  "
        f"({n_covered}/{n_actual} actual questions covered)",
        f"Precision          : {precision:.1%}  ({n_pred} predictions, {round(precision * n_pred):.0f} matched)",
        f"Avg Max Similarity : {avg_sim:.3f}",
        f"MRR                : {mrr:.3f}",
        f"Missed Questions   : {n_missed}",
    ]
    if n_iters > 1:
        prog = "  →  ".join(
            f"[{i}] {h.get('hit_rate', 0):.1%}" for i, h in enumerate(history)
        )
        lines.append(f"Refinement progress: {prog}")

    console.print(Panel("\n".join(lines), title="[bold magenta]Evaluation Metrics[/bold magenta]"))


def _print_predictions_table(questions: list, company: str, quarter: str, year: int, console) -> None:
    """Render a rich table of predicted questions."""
    if not questions:
        console.print("[yellow]No questions predicted.[/yellow]")
        return

    table = Table(
        title=f"Predicted Analyst Questions – {company} {quarter} {year}",
        show_lines=True,
        highlight=True,
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Question", min_width=50)
    table.add_column("Topic", width=20)
    table.add_column("Conf", width=7)
    table.add_column("Firm", width=10)
    table.add_column("Iter", width=5)

    for i, q in enumerate(questions, 1):
        conf = q.get("confidence", "Medium")
        conf_color = {"High": "green", "Medium": "yellow", "Low": "red"}.get(conf, "white")
        iteration = q.get("refinement_iteration", 0)
        iter_label = f"[dim]R{iteration}[/dim]" if iteration > 0 else "[dim]—[/dim]"
        table.add_row(
            str(i),
            q.get("question", ""),
            q.get("topic_area", ""),
            f"[{conf_color}]{conf}[/{conf_color}]",
            q.get("analyst_firm_type", ""),
            iter_label,
        )
    console.print(table)


if __name__ == "__main__":
    app()
