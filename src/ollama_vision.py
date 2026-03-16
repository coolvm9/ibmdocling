"""
Ollama-based vision analyzer for local Granite Vision processing.

Provides an alternative to Hugging Face transformers by using local Ollama instance
for vision analysis tasks.
"""

import logging
import time
import base64
import requests
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from PIL import Image
import io

from .config import ProcessingConfig, ModelConfig
from .utils.file_handler import FileHandler

logger = logging.getLogger(__name__)


class OllamaVisionAnalyzer:
    """
    Handles visual document analysis using local Ollama instance.
    
    Provides the same interface as GraniteVisionAnalyzer but uses Ollama backend
    for local processing without requiring GPU or Hugging Face dependencies.
    """
    
    def __init__(
        self,
        config: ProcessingConfig,
        model_config: ModelConfig,
        file_handler: Optional[FileHandler] = None
    ):
        """Initialize the Ollama Vision analyzer.
        
        Args:
            config: Processing configuration
            model_config: Model configuration
            file_handler: File handler instance (optional)
        """
        self.config = config
        self.model_config = model_config
        self.file_handler = file_handler or FileHandler()
        
        # Ollama configuration
        self.ollama_host = model_config.ollama_host
        self.ollama_model = model_config.ollama_model
        self.ollama_timeout = model_config.ollama_timeout
        
        # Analysis prompts (same as GraniteVisionAnalyzer)
        self._init_analysis_prompts()
        
        # Test connection to Ollama
        self._test_ollama_connection()
        
        logger.info("OllamaVisionAnalyzer initialized")
    
    def _init_analysis_prompts(self):
        """Initialize analysis prompts for different document elements."""
        self.prompts = {
            "document_overview": "Describe the overall content and structure of this document. What is the main topic and what type of document is this?",
            
            "chart_analysis": "Analyze this chart or graph. What type of visualization is this? What data does it show? What are the key insights or trends visible in the data?",
            
            "table_analysis": "Analyze this table. What information does it contain? What are the column headers and what kind of data is in each column? Are there any notable patterns or important values?",
            
            "figure_description": "Describe this figure or image. What does it show? If it's a diagram, explain its components and relationships. If it's a photograph, describe what is visible.",
            
            "text_extraction": "Extract all visible text from this image. Include headings, body text, captions, and any other readable text. Maintain the structure and formatting as much as possible.",
            
            "layout_analysis": "Analyze the layout of this document page. How is the content organized? What are the main sections or regions? How does the visual hierarchy work?",
        }
    
    def _test_ollama_connection(self):
        """Test connection to Ollama server."""
        try:
            response = requests.get(f"{self.ollama_host}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [model.get("name", "") for model in models]
                
                if self.ollama_model in model_names:
                    logger.info(f"✅ Connected to Ollama at {self.ollama_host}")
                    logger.info(f"✅ Model {self.ollama_model} is available")
                else:
                    logger.warning(f"⚠️  Model {self.ollama_model} not found in Ollama")
                    logger.info(f"Available models: {model_names}")
            else:
                logger.error(f"❌ Failed to connect to Ollama: HTTP {response.status_code}")
                
        except requests.RequestException as e:
            logger.error(f"❌ Cannot connect to Ollama at {self.ollama_host}: {e}")
            logger.info("💡 Make sure Ollama is running: ollama serve")
    
    def analyze_document(
        self,
        document_path: Union[str, Path],
        image_paths: Optional[List[Path]] = None,
        output_dir: Optional[Path] = None,
        save_results: bool = True
    ):
        """Analyze a document using Ollama Vision.
        
        Args:
            document_path: Path to the original document
            image_paths: List of paths to document page images
            output_dir: Directory to save results (optional)
            save_results: Whether to save analysis results
            
        Returns:
            VisionResults with analysis results
        """
        from .granite_vision import VisionResults  # Import here to avoid circular imports
        
        start_time = time.time()
        doc_path = Path(document_path)
        results = VisionResults(
            document_path=doc_path,
            processing_time=0.0
        )
        
        try:
            if not self.config.enable_vision_analysis:
                results.add_warning("Vision analysis is disabled in configuration")
                results.processing_time = time.time() - start_time
                return results
            
            logger.info(f"Starting Ollama vision analysis for: {doc_path}")
            
            # Get document images
            if image_paths is None:
                image_paths = self._extract_document_images(doc_path)
            
            if not image_paths:
                results.add_error("No document images available for analysis")
                results.processing_time = time.time() - start_time
                return results
            
            # Perform different types of analysis using Ollama
            self._analyze_overall_document_ollama(image_paths, results)
            
            if self.config.enable_chart_extraction:
                self._analyze_charts_and_graphs_ollama(image_paths, results)
            
            if self.config.enable_table_analysis:
                self._analyze_tables_ollama(image_paths, results)
            
            self._analyze_figures_and_images_ollama(image_paths, results)
            self._extract_visual_text_ollama(image_paths, results)
            self._analyze_layout_ollama(image_paths, results)
            
            # Add processing metadata
            self._add_processing_metadata(results)
            
            # Save results if requested
            if save_results and output_dir:
                self._save_vision_results(results, output_dir)
            
            results.processing_time = time.time() - start_time
            logger.info(f"Ollama vision analysis completed in {results.processing_time:.2f}s: {doc_path}")
            
        except Exception as e:
            results.add_error(f"Ollama vision analysis failed: {str(e)}")
            results.processing_time = time.time() - start_time
            logger.error(f"Ollama vision analysis error for {doc_path}: {e}")
        
        return results
    
    def _analyze_single_image_ollama(self, image_path: Path, prompt: str) -> Optional[str]:
        """Analyze a single image with Ollama.
        
        Args:
            image_path: Path to the image
            prompt: Analysis prompt
            
        Returns:
            Analysis result text
        """
        try:
            # Load and encode image
            with open(image_path, "rb") as image_file:
                image_data = image_file.read()
                image_b64 = base64.b64encode(image_data).decode('utf-8')
            
            # Prepare request for Ollama
            payload = {
                "model": self.ollama_model,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False
            }
            
            # Send request to Ollama
            response = requests.post(
                f"{self.ollama_host}/api/generate",
                json=payload,
                timeout=self.ollama_timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                logger.error(f"Ollama request failed: HTTP {response.status_code}")
                return None
                
        except Exception as e:
            logger.error(f"Error analyzing image {image_path} with Ollama: {e}")
            return None
    
    def _analyze_overall_document_ollama(self, image_paths: List[Path], results):
        """Analyze overall document content using Ollama."""
        if not image_paths:
            return
        
        description = self._analyze_single_image_ollama(
            image_paths[0],
            self.prompts["document_overview"]
        )
        
        if description:
            results.document_description = description
            logger.debug("Overall document analysis completed with Ollama")
    
    def _analyze_charts_and_graphs_ollama(self, image_paths: List[Path], results):
        """Analyze charts and graphs using Ollama."""
        chart_analyses = []
        
        for i, image_path in enumerate(image_paths):
            analysis = self._analyze_single_image_ollama(
                image_path,
                self.prompts["chart_analysis"]
            )
            
            if analysis and ("chart" in analysis.lower() or "graph" in analysis.lower() or "plot" in analysis.lower()):
                chart_analyses.append({
                    "page": i + 1,
                    "image_path": str(image_path),
                    "analysis": analysis,
                    "type": self._identify_chart_type(analysis),
                })
        
        results.chart_analyses = chart_analyses if chart_analyses else None
        logger.debug(f"Ollama chart analysis found {len(chart_analyses)} charts")
    
    def _analyze_tables_ollama(self, image_paths: List[Path], results):
        """Analyze tables using Ollama."""
        table_analyses = []
        
        for i, image_path in enumerate(image_paths):
            analysis = self._analyze_single_image_ollama(
                image_path,
                self.prompts["table_analysis"]
            )
            
            if analysis and "table" in analysis.lower():
                table_analyses.append({
                    "page": i + 1,
                    "image_path": str(image_path),
                    "analysis": analysis,
                    "structure": self._extract_table_structure(analysis),
                })
        
        results.table_analyses = table_analyses if table_analyses else None
        logger.debug(f"Ollama table analysis found {len(table_analyses)} tables")
    
    def _analyze_figures_and_images_ollama(self, image_paths: List[Path], results):
        """Analyze figures and images using Ollama."""
        figure_descriptions = []
        
        for i, image_path in enumerate(image_paths):
            description = self._analyze_single_image_ollama(
                image_path,
                self.prompts["figure_description"]
            )
            
            if description:
                figure_descriptions.append({
                    "page": i + 1,
                    "image_path": str(image_path),
                    "description": description,
                    "elements": self._identify_visual_elements(description),
                })
        
        results.figure_descriptions = figure_descriptions
        logger.debug(f"Ollama figure analysis completed for {len(figure_descriptions)} pages")
    
    def _extract_visual_text_ollama(self, image_paths: List[Path], results):
        """Extract text visible in document images using Ollama."""
        extracted_texts = []
        
        for i, image_path in enumerate(image_paths):
            text = self._analyze_single_image_ollama(
                image_path,
                self.prompts["text_extraction"]
            )
            
            if text:
                extracted_texts.append(f"Page {i + 1}:\\n{text}")
        
        results.extracted_text = "\\n\\n".join(extracted_texts) if extracted_texts else None
        logger.debug("Ollama visual text extraction completed")
    
    def _analyze_layout_ollama(self, image_paths: List[Path], results):
        """Analyze document layout using Ollama."""
        layout_info = {}
        
        for i, image_path in enumerate(image_paths):
            layout = self._analyze_single_image_ollama(
                image_path,
                self.prompts["layout_analysis"]
            )
            
            if layout:
                layout_info[f"page_{i + 1}"] = {
                    "layout_description": layout,
                    "structure_elements": self._parse_layout_elements(layout),
                }
        
        results.layout_understanding = layout_info if layout_info else None
        logger.debug("Ollama layout analysis completed")
    
    def _extract_document_images(self, document_path: Path) -> List[Path]:
        """Extract images from document for vision analysis."""
        # Same implementation as GraniteVisionAnalyzer
        try:
            if document_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
                return [document_path]
            elif document_path.suffix.lower() == '.pdf':
                logger.warning("PDF to image conversion not implemented. Using placeholder.")
                return []
            else:
                logger.warning(f"Unsupported document format for vision analysis: {document_path.suffix}")
                return []
        except Exception as e:
            logger.error(f"Error extracting document images: {e}")
            return []
    
    def _identify_chart_type(self, analysis: str) -> str:
        """Identify chart type from analysis text."""
        analysis_lower = analysis.lower()
        
        if "bar chart" in analysis_lower or "bar graph" in analysis_lower:
            return "bar_chart"
        elif "line chart" in analysis_lower or "line graph" in analysis_lower:
            return "line_chart"
        elif "pie chart" in analysis_lower:
            return "pie_chart"
        elif "scatter plot" in analysis_lower or "scatterplot" in analysis_lower:
            return "scatter_plot"
        elif "histogram" in analysis_lower:
            return "histogram"
        elif "heatmap" in analysis_lower:
            return "heatmap"
        else:
            return "unknown"
    
    def _extract_table_structure(self, analysis: str) -> Dict[str, Any]:
        """Extract table structure information from analysis."""
        return {
            "has_headers": "header" in analysis.lower() or "column" in analysis.lower(),
            "estimated_rows": analysis.lower().count("row"),
            "estimated_columns": analysis.lower().count("column"),
        }
    
    def _identify_visual_elements(self, description: str) -> List[str]:
        """Identify visual elements from description."""
        elements = []
        description_lower = description.lower()
        
        element_keywords = [
            "image", "photo", "diagram", "chart", "graph", "table",
            "figure", "illustration", "logo", "text", "heading",
            "paragraph", "list", "button", "link"
        ]
        
        for keyword in element_keywords:
            if keyword in description_lower:
                elements.append(keyword)
        
        return elements
    
    def _parse_layout_elements(self, layout: str) -> List[Dict[str, Any]]:
        """Parse layout elements from layout description."""
        elements = []
        layout_lower = layout.lower()
        
        if "header" in layout_lower or "title" in layout_lower:
            elements.append({"type": "header", "confidence": 0.8})
        
        if "footer" in layout_lower:
            elements.append({"type": "footer", "confidence": 0.8})
        
        if "sidebar" in layout_lower:
            elements.append({"type": "sidebar", "confidence": 0.7})
        
        if "column" in layout_lower:
            elements.append({"type": "columns", "confidence": 0.9})
        
        return elements
    
    def _add_processing_metadata(self, results):
        """Add processing metadata to results."""
        results.model_info = {
            "backend": "ollama",
            "model_name": self.ollama_model,
            "ollama_host": self.ollama_host,
            "timeout": self.ollama_timeout,
        }
        
        results.processing_metadata = {
            "vision_analysis_enabled": self.config.enable_vision_analysis,
            "chart_extraction_enabled": self.config.enable_chart_extraction,
            "table_analysis_enabled": self.config.enable_table_analysis,
            "analysis_depth": self.config.vision_analysis_depth,
        }
    
    def _save_vision_results(self, results, output_dir: Path):
        """Save vision analysis results to files."""
        try:
            vision_dir = output_dir / "vision_analysis"
            vision_dir.mkdir(exist_ok=True)
            
            # Save complete results
            self.file_handler.save_json(
                results.to_dict(),
                vision_dir / "ollama_vision_results.json"
            )
            
            # Save specific analyses
            if results.chart_analyses:
                self.file_handler.save_json(
                    results.chart_analyses,
                    vision_dir / "chart_analysis.json"
                )
            
            if results.table_analyses:
                self.file_handler.save_json(
                    results.table_analyses,
                    vision_dir / "table_analysis.json"
                )
            
            if results.extracted_text:
                self.file_handler.save_text(
                    results.extracted_text,
                    vision_dir / "extracted_text.txt"
                )
            
            if results.document_description:
                self.file_handler.save_text(
                    results.document_description,
                    vision_dir / "document_overview.txt"
                )
            
            logger.info(f"Ollama vision results saved to: {vision_dir}")
            
        except Exception as e:
            results.add_error(f"Failed to save Ollama vision results: {str(e)}")
            logger.error(f"Error saving Ollama vision results to {output_dir}: {e}")
    
    def cleanup(self):
        """Cleanup resources (no-op for Ollama)."""
        logger.info("Ollama Vision analyzer cleanup completed")