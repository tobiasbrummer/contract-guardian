"""
CLI for Contract Guardian.

This module provides a command-line interface for analyzing contract changes.
Built with Typer for a modern CLI experience with automatic help generation.

Commands:
    guardian analyze <old> <new>  - Compare two documents
    guardian ingest <document>    - Index a document (partial implementation)
    guardian version              - Show version info

Analyze Command Flow:
    1. Parse both documents with Docling
    2. Split into sentences with SpaCy
    3. Build DocumentInfo objects
    4. Run SentenceDiffer to match sentences
    5. Run EvidenceCollector on changed pairs
    6. Optionally run LLMCritic for verdicts
    7. Output JSON result

Example Usage:
    # Basic analysis
    guardian analyze contract_v1.pdf contract_v2.pdf

    # Save to file
    guardian analyze old.pdf new.pdf -o result.json

    # Skip LLM (faster)
    guardian analyze old.pdf new.pdf --no-llm

    # Verbose output
    guardian analyze old.pdf new.pdf -v

Entry Point:
    Configured in pyproject.toml as [tool.poetry.scripts]:
    guardian = "cg.cli.main:main"
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    name="guardian",
    help="Contract Guardian - Analyze contract changes",
    no_args_is_help=True,
)


def setup_logging(verbose: bool) -> None:
    """
    Configure logging for CLI commands.

    Args:
        verbose: If True, set DEBUG level; otherwise INFO
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )
    # Suppress noisy loggers
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)


@app.command()
def analyze(
    old: Annotated[Path, typer.Argument(help="Path to old document")],
    new: Annotated[Path, typer.Argument(help="Path to new document")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output JSON file"),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Verbose output"),
    ] = False,
    no_llm: Annotated[
        bool,
        typer.Option("--no-llm", help="Skip LLM verdict (faster)"),
    ] = False,
) -> None:
    """
    Compare two documents and find changes.

    Parses both documents, matches sentences, and generates evidence
    for each change. Optionally runs LLM for final verdicts.
    """
    setup_logging(verbose)
    logger = logging.getLogger(__name__)

    # Validate paths
    if not old.exists():
        typer.echo(f"Error: File not found: {old}", err=True)
        raise typer.Exit(1)
    if not new.exists():
        typer.echo(f"Error: File not found: {new}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Analyzing changes: {old.name} -> {new.name}")

    try:
        from cg.analysis import EvidenceCollector, SentenceDiffer
        from cg.embeddings import DenseEncoder, ModelManager
        from cg.ingest import DocumentParser, SentenceSplitter, hash_sentence
        from cg.models import DocumentInfo, SentenceInfo, Settings

        settings = Settings()
        manager = ModelManager(settings)

        # Parse documents
        typer.echo("Parsing documents...")
        parser = DocumentParser()
        text_old = parser.parse(old)
        text_new = parser.parse(new)

        # Split into sentences
        typer.echo("Splitting into sentences...")
        splitter = SentenceSplitter(model_name=settings.models.sentences)
        sents_old = splitter.split(text_old)
        sents_new = splitter.split(text_new)

        # Build document objects
        doc_old = DocumentInfo(
            id=str(old),
            source_path=str(old),
            full_text=text_old,
            sentences=[
                SentenceInfo(
                    idx=i,
                    text=text,
                    char_offset=(start, end),
                    content_hash=hash_sentence(text),
                )
                for i, (text, start, end) in enumerate(sents_old)
            ],
        )

        doc_new = DocumentInfo(
            id=str(new),
            source_path=str(new),
            full_text=text_new,
            sentences=[
                SentenceInfo(
                    idx=i,
                    text=text,
                    char_offset=(start, end),
                    content_hash=hash_sentence(text),
                )
                for i, (text, start, end) in enumerate(sents_new)
            ],
        )

        typer.echo(f"Old: {len(doc_old.sentences)} sentences")
        typer.echo(f"New: {len(doc_new.sentences)} sentences")

        # Diff documents
        typer.echo("Computing diff...")
        dense_encoder = DenseEncoder(manager)
        differ = SentenceDiffer(dense_encoder)
        diff_result = differ.diff_documents(doc_old, doc_new)

        typer.echo(f"Matched: {len(diff_result.matched)}")
        typer.echo(f"Missing: {len(diff_result.missing)}")
        typer.echo(f"Added: {len(diff_result.added)}")

        # Collect evidence for changed sentences
        changed_matches = [m for m in diff_result.matched if m.match_type != "exact"]
        typer.echo(f"Changed sentences: {len(changed_matches)}")

        if changed_matches:
            typer.echo("Collecting evidence...")
            from cg.analysis import (
                EntityChecker,
                GrammarChecker,
                NLIChecker,
                QuantityChecker,
                SparseChecker,
            )

            nli_checker = NLIChecker(manager)
            quantity_checker = QuantityChecker()
            entity_checker = EntityChecker(manager)
            grammar_checker = GrammarChecker(manager)
            sparse_checker = SparseChecker(manager)

            collector = EvidenceCollector(
                nli_checker=nli_checker,
                quantity_checker=quantity_checker,
                entity_checker=entity_checker,
                entity_position_checker=None,  # Optional - not used in CLI
                grammar_checker=grammar_checker,
                sparse_checker=sparse_checker,
            )

            evidences = []
            for match in changed_matches:
                sent_old_obj = doc_old.sentences[match.old_idx]
                sent_new_obj = doc_new.sentences[match.new_idx]
                evidence = collector.collect_evidence(
                    sent_old_obj, sent_new_obj, match.score
                )
                evidences.append(evidence)

            # LLM verdicts
            verdicts = []
            if not no_llm and settings.llm.base_url:
                # Free VRAM for LLM
                typer.echo("Unloading NLP models to free VRAM...")

                # Delete all objects holding model references
                splitter.unload()  # SpaCy model from sentence splitting
                del splitter
                del differ  # Holds reference to dense_encoder
                del dense_encoder
                del nli_checker
                del entity_checker
                del grammar_checker
                del sparse_checker
                del collector

                manager.unload_all()
                
                import gc
                import torch
                
                gc.collect()
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                typer.echo("Generating verdicts...")
                from cg.verdict import LLMCritic

                with LLMCritic(settings) as critic:
                    for ev in evidences:
                        verdict = critic.evaluate(ev)
                        verdicts.append(verdict)

            # Build result
            from datetime import datetime

            from cg.models import AnalysisResult

            result = AnalysisResult(
                document_old_id=doc_old.id,
                document_new_id=doc_new.id,
                analyzed_at=datetime.now().isoformat(),
                total_sentences_old=len(doc_old.sentences),
                total_sentences_new=len(doc_new.sentences),
                matched_sentences=len(diff_result.matched),
                sentence_matches=evidences,
                missing_sentences=diff_result.missing,
                added_sentences=diff_result.added,
                verdicts=verdicts,
                contradiction_count=sum(1 for v in verdicts if v.change_type.value == "contradiction"),
                modification_count=sum(1 for v in verdicts if v.change_type.value == "modification"),
                paraphrase_count=sum(1 for v in verdicts if v.change_type.value == "paraphrase"),
                trivial_count=sum(1 for v in verdicts if v.change_type.value == "trivial"),
            )

            # Output
            result_json = result.model_dump_json(indent=2)

            if output:
                output.write_text(result_json)
                typer.echo(f"Results written to: {output}")
            else:
                typer.echo("\n--- Results ---")
                typer.echo(result_json)

        else:
            typer.echo("No changes detected (all sentences match exactly).")

    except ImportError as e:
        typer.echo(f"Error: Missing dependency: {e}", err=True)
        raise typer.Exit(1)
    except Exception as e:
        logger.exception("Analysis failed")
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def ingest(
    document: Annotated[Path, typer.Argument(help="Path to document")],
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Verbose output"),
    ] = False,
) -> None:
    """
    Index a document for later analysis.

    Parses the document and stores it in the database.
    Note: Full embedding indexing not yet implemented.
    """
    setup_logging(verbose)

    if not document.exists():
        typer.echo(f"Error: File not found: {document}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Indexing: {document}")

    try:
        from cg.ingest import DocumentParser, SentenceSplitter
        from cg.models import Settings

        settings = Settings()

        parser = DocumentParser()
        text = parser.parse(document)

        splitter = SentenceSplitter()
        sentences = splitter.split(text)

        typer.echo(f"Parsed {len(sentences)} sentences")
        typer.echo("(Full indexing with embeddings not yet implemented)")

    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def version() -> None:
    """Show version information."""
    typer.echo("Contract Guardian v0.1.0")


def main() -> None:
    """
    Entry point for the CLI.

    Called by the 'guardian' command configured in pyproject.toml.
    """
    app()


if __name__ == "__main__":
    main()
