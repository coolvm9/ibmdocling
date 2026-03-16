"""
Enhanced CLI interface for the Docling + Granite Vision pipeline.

Provides comprehensive command-line interface for document processing,
batch operations, and pipeline configuration.
"""

import sys
import logging
from pathlib import Path
from typing import List, Optional
import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.table import Table
from rich.panel import Panel
from rich import print as rich_print

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.pipeline import DocumentAnalysisPipeline, process_document_simple
from src.config import ProcessingConfig, ModelConfig, config_manager
from src.utils.file_handler import FileHandler
from src.utils.validation import DocumentValidator

console = Console()
logger = logging.getLogger(__name__)


@click.group(invoke_without_command=True)
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose output')
@click.option('--config', '-c', type=click.Path(exists=True), help='Configuration file path')
@click.pass_context
def main(ctx, verbose: bool, config: Optional[str]):
    """
    Docling + Granite Vision Document Analysis Pipeline
    
    A comprehensive system for intelligent document processing combining
    IBM Docling's document parsing with Granite Vision's visual analysis.
    """
    # Initialize context
    ctx.ensure_object(dict)
    ctx.obj['verbose'] = verbose
    ctx.obj['config_path'] = Path(config) if config else None
    
    # If no subcommand is provided, show help
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())
        
        # Show quick start info
        console.print("\n[bold blue]Quick Start Examples:[/bold blue]")
        console.print("  [green]ibmdocling process document.pdf[/green]                 # Process single document")
        console.print("  [green]ibmdocling batch data/input --format pdf[/green]      # Process PDF files in directory")
        console.print("  [green]ibmdocling process document.pdf --mode fast[/green]  # Fast processing mode")
        console.print("  [green]ibmdocling config show[/green]                        # Show current configuration")


@main.command()
@click.argument('document_path', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output directory')
@click.option('--mode', '-m', 
              type=click.Choice(['fast', 'standard', 'comprehensive'], case_sensitive=False),
              default='standard', help='Processing mode')
@click.option('--no-vision', is_flag=True, help='Disable vision analysis')
@click.option('--no-save', is_flag=True, help='Do not save results to files')
@click.option('--vision-backend', 
              type=click.Choice(['huggingface', 'ollama'], case_sensitive=False),
              default='huggingface', help='Vision processing backend')
@click.option('--ollama-host', default='http://localhost:11434', 
              help='Ollama server URL')
@click.option('--ollama-model', default='llava:latest',
              help='Ollama model name')
@click.option('--format', 'output_formats', multiple=True, 
              type=click.Choice(['json', 'markdown', 'doctags'], case_sensitive=False),
              help='Output formats (can be specified multiple times)')
@click.pass_context
def process(ctx, document_path: str, output: Optional[str], mode: str, 
           no_vision: bool, no_save: bool, vision_backend: str,
           ollama_host: str, ollama_model: str, output_formats: List[str]):
    """Process a single document through the analysis pipeline."""
    
    try:
        doc_path = Path(document_path)
        
        # Setup output directory
        if output:
            output_dir = Path(output)
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = None
        
        # Configure processing
        enable_vision = not no_vision
        save_results = not no_save
        
        # Create custom model config for backend selection
        model_config = config_manager.load_model_config(
            vision_backend=vision_backend,
            ollama_host=ollama_host,
            ollama_model=ollama_model
        )
        
        with console.status(f"[bold green]Processing {doc_path.name} with {vision_backend}..."):
            # Create pipeline with custom configuration
            config = ProcessingConfig(
                mode=mode,
                enable_vision_analysis=enable_vision,
                output_directory=output_dir or Path("data/results")
            )
            
            pipeline = DocumentAnalysisPipeline(config, model_config)
            
            try:
                result = pipeline.process_document(
                    doc_path,
                    output_dir=output_dir,
                    save_results=save_results
                )
            finally:
                pipeline.cleanup()
        
        # Display results
        _display_processing_result(result, console)
        
        if result.success:
            console.print(f"\n✅ [green]Successfully processed:[/green] {doc_path}")
            if output_dir:
                console.print(f"📁 [blue]Results saved to:[/blue] {output_dir}")
        else:
            console.print(f"\n❌ [red]Processing failed for:[/red] {doc_path}")
            for error in result.errors:
                console.print(f"   [red]Error:[/red] {error}")
    
    except Exception as e:
        console.print(f"\n❌ [red]Error processing document:[/red] {str(e)}")
        if ctx.obj.get('verbose'):
            console.print_exception()
        sys.exit(1)


@main.command()
@click.argument('input_dir', type=click.Path(exists=True, file_okay=False, dir_okay=True))
@click.option('--output', '-o', type=click.Path(), help='Output base directory')
@click.option('--format', 'formats', multiple=True, 
              type=click.Choice(['pdf', 'docx', 'pptx', 'html', 'png', 'jpg'], case_sensitive=False),
              help='Input file formats to process')
@click.option('--mode', '-m', 
              type=click.Choice(['fast', 'standard', 'comprehensive'], case_sensitive=False),
              default='standard', help='Processing mode')
@click.option('--no-vision', is_flag=True, help='Disable vision analysis')
@click.option('--recursive/--no-recursive', default=True, help='Search subdirectories')
@click.option('--max-workers', type=int, help='Maximum number of parallel workers')
@click.option('--continue-on-error', is_flag=True, help='Continue processing on errors')
@click.pass_context
def batch(ctx, input_dir: str, output: Optional[str], formats: List[str],
          mode: str, no_vision: bool, recursive: bool, max_workers: Optional[int],
          continue_on_error: bool):
    """Process multiple documents in a directory."""
    
    try:
        input_path = Path(input_dir)
        
        # Setup configuration
        config = _load_configuration(ctx.obj.get('config_path'))
        config.mode = mode
        config.enable_vision_analysis = not no_vision
        if max_workers:
            config.max_workers = max_workers
        
        model_config = config_manager.load_model_config()
        
        # Setup output directory
        if output:
            output_dir = Path(output)
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = config.output_directory
        
        # Find documents
        file_handler = FileHandler()
        search_formats = list(formats) if formats else ['pdf', 'docx', 'pptx', 'html']
        
        console.print(f"🔍 [blue]Searching for documents in:[/blue] {input_path}")
        console.print(f"📄 [blue]File formats:[/blue] {', '.join(search_formats)}")
        
        document_paths = []
        for doc_path, metadata in file_handler.find_documents(
            input_path, 
            formats=search_formats, 
            recursive=recursive
        ):
            document_paths.append(doc_path)
        
        if not document_paths:
            console.print(f"⚠️  [yellow]No documents found in {input_path}[/yellow]")
            return
        
        console.print(f"📚 [green]Found {len(document_paths)} documents to process[/green]")
        
        # Initialize pipeline
        pipeline = DocumentAnalysisPipeline(config, model_config)
        
        try:
            # Process documents with progress bar
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeRemainingColumn(),
                console=console
            ) as progress:
                
                task = progress.add_task("Processing documents...", total=len(document_paths))
                
                results = []
                successful = 0
                failed = 0
                
                for i, doc_path in enumerate(document_paths):
                    progress.update(task, description=f"Processing {doc_path.name}...")
                    
                    try:
                        doc_output_dir = file_handler.create_output_directory(
                            output_dir, doc_path.stem
                        )
                        
                        result = pipeline.process_document(
                            doc_path,
                            output_dir=doc_output_dir,
                            save_results=True
                        )
                        
                        results.append(result)
                        
                        if result.success:
                            successful += 1
                        else:
                            failed += 1
                            if not continue_on_error:
                                console.print(f"\n❌ [red]Processing failed for {doc_path}[/red]")
                                for error in result.errors:
                                    console.print(f"   [red]Error:[/red] {error}")
                    
                    except Exception as e:
                        failed += 1
                        console.print(f"\n❌ [red]Exception processing {doc_path}:[/red] {str(e)}")
                        if not continue_on_error:
                            break
                    
                    progress.advance(task)
            
            # Display batch summary
            _display_batch_summary(results, successful, failed, console)
            
        finally:
            pipeline.cleanup()
    
    except Exception as e:
        console.print(f"\n❌ [red]Batch processing error:[/red] {str(e)}")
        if ctx.obj.get('verbose'):
            console.print_exception()
        sys.exit(1)


@main.group()
def config():
    """Configuration management commands."""
    pass


@config.command('show')
@click.pass_context
def config_show(ctx):
    """Show current configuration."""
    try:
        config = _load_configuration(ctx.obj.get('config_path'))
        model_config = config_manager.load_model_config()
        
        # Display configuration
        table = Table(title="Current Configuration")
        table.add_column("Setting", style="cyan")
        table.add_column("Value", style="magenta")
        
        # Processing settings
        table.add_row("Processing Mode", config.mode)
        table.add_row("Vision Analysis", "✅ Enabled" if config.enable_vision_analysis else "❌ Disabled")
        table.add_row("Chart Extraction", "✅ Enabled" if config.enable_chart_extraction else "❌ Disabled")
        table.add_row("Table Analysis", "✅ Enabled" if config.enable_table_analysis else "❌ Disabled")
        table.add_row("Output Directory", str(config.output_directory))
        table.add_row("Max Workers", str(config.max_workers or "Auto"))
        table.add_row("Log Level", config.log_level)
        
        # Model settings
        table.add_row("", "")  # Separator
        table.add_row("Vision Model", model_config.vision_model_name)
        table.add_row("Model Device", model_config.vision_model_device)
        table.add_row("Model Dtype", model_config.vision_model_dtype)
        table.add_row("Use OCR", "✅ Yes" if model_config.docling_use_ocr else "❌ No")
        table.add_row("Table Detection", "✅ Yes" if model_config.docling_table_detection else "❌ No")
        
        console.print(table)
    
    except Exception as e:
        console.print(f"❌ [red]Error loading configuration:[/red] {str(e)}")


@config.command('set')
@click.argument('key')
@click.argument('value')
@click.pass_context
def config_set(ctx, key: str, value: str):
    """Set a configuration value."""
    try:
        config = _load_configuration(ctx.obj.get('config_path'))
        
        # Parse boolean values
        if value.lower() in ('true', '1', 'yes', 'on'):
            value = True
        elif value.lower() in ('false', '0', 'no', 'off'):
            value = False
        
        # Set the value
        if hasattr(config, key):
            setattr(config, key, value)
            config_manager.save_config(config)
            console.print(f"✅ [green]Set {key} = {value}[/green]")
        else:
            console.print(f"❌ [red]Unknown configuration key:[/red] {key}")
    
    except Exception as e:
        console.print(f"❌ [red]Error setting configuration:[/red] {str(e)}")


@main.command()
@click.argument('document_path', type=click.Path(exists=True))
@click.pass_context
def validate(ctx, document_path: str):
    """Validate a document for processing."""
    try:
        doc_path = Path(document_path)
        
        validator = DocumentValidator()
        
        with console.status(f"[bold yellow]Validating {doc_path.name}..."):
            result = validator.validate_document(doc_path, check_content=True)
        
        # Display validation results
        if result.is_valid:
            console.print(f"✅ [green]Document validation passed:[/green] {doc_path}")
            
            # Show document info
            info_table = Table(title="Document Information")
            info_table.add_column("Property", style="cyan")
            info_table.add_column("Value", style="green")
            
            info_table.add_row("File Type", result.file_type or "Unknown")
            info_table.add_row("File Size", f"{result.file_size:,} bytes" if result.file_size else "Unknown")
            info_table.add_row("MIME Type", result.mime_type or "Unknown")
            
            console.print(info_table)
        else:
            console.print(f"❌ [red]Document validation failed:[/red] {doc_path}")
            for error in result.errors:
                console.print(f"   [red]Error:[/red] {error}")
        
        # Show warnings
        if result.warnings:
            console.print("\n⚠️  [yellow]Warnings:[/yellow]")
            for warning in result.warnings:
                console.print(f"   [yellow]Warning:[/yellow] {warning}")
    
    except Exception as e:
        console.print(f"❌ [red]Validation error:[/red] {str(e)}")


@main.command()
def info():
    """Show system information and status."""
    try:
        import torch
        import platform
        
        # System info
        info_table = Table(title="System Information")
        info_table.add_column("Component", style="cyan")
        info_table.add_column("Status", style="green")
        info_table.add_column("Details", style="yellow")
        
        # Python and platform
        info_table.add_row("Python Version", "✅ Available", platform.python_version())
        info_table.add_row("Platform", "✅ Available", platform.platform())
        
        # PyTorch
        torch_status = "✅ Available" if torch.cuda.is_available() else "⚠️  CPU Only"
        torch_details = f"CUDA {torch.version.cuda}" if torch.cuda.is_available() else "CPU"
        info_table.add_row("PyTorch", torch_status, torch_details)
        
        # Dependencies
        try:
            import transformers
            info_table.add_row("Transformers", "✅ Available", transformers.__version__)
        except ImportError:
            info_table.add_row("Transformers", "❌ Missing", "pip install transformers")
        
        try:
            import docling
            info_table.add_row("Docling", "✅ Available", "Installed")
        except ImportError:
            info_table.add_row("Docling", "❌ Missing", "pip install docling")
        
        console.print(info_table)
        
        # Model availability
        model_table = Table(title="Model Status")
        model_table.add_column("Model", style="cyan")
        model_table.add_column("Status", style="green")
        
        # Check if models are accessible
        try:
            from transformers import AutoProcessor
            AutoProcessor.from_pretrained("ibm-granite/granite-vision-3.2-2b")
            model_table.add_row("Granite Vision 3.2 2B", "✅ Available")
        except Exception:
            model_table.add_row("Granite Vision 3.2 2B", "⚠️  Not Downloaded")
        
        console.print(model_table)
    
    except Exception as e:
        console.print(f"❌ [red]Error getting system info:[/red] {str(e)}")


def _load_configuration(config_path: Optional[Path]) -> ProcessingConfig:
    """Load processing configuration."""
    return config_manager.load_config(config_path=config_path)


def _display_processing_result(result, console):
    """Display processing results in a formatted way."""
    
    # Create summary panel
    if result.success:
        status_color = "green"
        status_icon = "✅"
        status_text = "SUCCESS"
    else:
        status_color = "red"
        status_icon = "❌"
        status_text = "FAILED"
    
    summary_text = f"{status_icon} Status: [{status_color}]{status_text}[/{status_color}]\n"
    summary_text += f"⏱️  Processing Time: {result.total_processing_time:.2f}s\n"
    
    if result.insights:
        summary_text += f"💡 Insights: {len(result.insights)} found\n"
    
    if result.errors:
        summary_text += f"❌ Errors: {len(result.errors)}\n"
    
    if result.warnings:
        summary_text += f"⚠️  Warnings: {len(result.warnings)}\n"
    
    console.print(Panel(summary_text, title="Processing Results", border_style=status_color))
    
    # Show insights if available
    if result.insights:
        console.print("\n💡 [bold blue]Key Insights:[/bold blue]")
        for insight in result.insights[:5]:  # Show first 5 insights
            console.print(f"   • {insight}")


def _display_batch_summary(results, successful: int, failed: int, console):
    """Display batch processing summary."""
    
    total = len(results)
    success_rate = (successful / total * 100) if total > 0 else 0
    
    summary_text = f"📊 Total Documents: {total}\n"
    summary_text += f"✅ Successful: {successful}\n"
    summary_text += f"❌ Failed: {failed}\n"
    summary_text += f"📈 Success Rate: {success_rate:.1f}%\n"
    
    if results:
        total_time = sum(r.total_processing_time for r in results)
        avg_time = total_time / len(results)
        summary_text += f"⏱️  Total Time: {total_time:.2f}s\n"
        summary_text += f"⏱️  Average Time: {avg_time:.2f}s per document"
    
    panel_style = "green" if failed == 0 else "yellow" if successful > failed else "red"
    console.print(Panel(summary_text, title="Batch Processing Summary", border_style=panel_style))


if __name__ == "__main__":
    main()
