"""
Granite Vision analyzer for intelligent visual document analysis.

Integrates IBM's Granite Vision model for visual understanding of documents,
including chart interpretation, table analysis, and visual content extraction.
"""

import logging
import time
import torch
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
from dataclasses import dataclass, field
import json
from PIL import Image
import io
import base64

from transformers import AutoProcessor, AutoModelForVision2Seq
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
from accelerate import Accelerator

from .config import ProcessingConfig, ModelConfig
from .utils.file_handler import FileHandler

logger = logging.getLogger(__name__)


@dataclass
class VisionResults:
    """Results from Granite Vision analysis."""
    
    # Basic information
    document_path: Path
    processing_time: float
    success: bool = True
    
    # Visual analysis results
    document_description: Optional[str] = None
    chart_analyses: Optional[List[Dict[str, Any]]] = None
    table_analyses: Optional[List[Dict[str, Any]]] = None
    figure_descriptions: Optional[List[Dict[str, Any]]] = None
    
    # Content extraction
    extracted_text: Optional[str] = None
    visual_elements: Optional[List[Dict[str, Any]]] = None
    layout_understanding: Optional[Dict[str, Any]] = None
    
    # Metadata
    model_info: Optional[Dict[str, Any]] = None
    processing_metadata: Optional[Dict[str, Any]] = None
    
    # Error handling
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    def add_error(self, message: str):
        """Add an error message."""
        self.errors.append(message)
        self.success = False
    
    def add_warning(self, message: str):
        """Add a warning message."""
        self.warnings.append(message)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary."""
        return {
            "document_path": str(self.document_path),
            "processing_time": self.processing_time,
            "success": self.success,
            "document_description": self.document_description,
            "chart_analyses": self.chart_analyses,
            "table_analyses": self.table_analyses,
            "figure_descriptions": self.figure_descriptions,
            "extracted_text": self.extracted_text,
            "visual_elements": self.visual_elements,
            "layout_understanding": self.layout_understanding,
            "model_info": self.model_info,
            "processing_metadata": self.processing_metadata,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class GraniteVisionAnalyzer:
    """
    Handles visual document analysis using IBM's Granite Vision model.
    
    Provides intelligent analysis of charts, tables, images, and document layout
    for enhanced document understanding.
    """
    
    def __init__(
        self,
        config: ProcessingConfig,
        model_config: ModelConfig,
        file_handler: Optional[FileHandler] = None
    ):
        """Initialize the Granite Vision analyzer.
        
        Args:
            config: Processing configuration
            model_config: Model configuration
            file_handler: File handler instance (optional)
        """
        self.config = config
        self.model_config = model_config
        self.file_handler = file_handler or FileHandler()
        
        # Model components
        self.processor = None
        self.model = None
        self.device = None
        self.accelerator = None
        
        # Analysis prompts
        self._init_analysis_prompts()
        
        # Initialize model if vision analysis is enabled
        if config.enable_vision_analysis:
            self._init_model()
        
        logger.info("GraniteVisionAnalyzer initialized")
    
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
    
    def _init_model(self):
        """Initialize the Granite Vision model."""
        try:
            logger.info(f"Loading Granite Vision model: {self.model_config.vision_model_name}")

            # If Flash Attention was requested but not installed, disable it and continue.
            # This prevents hard failures on platforms (e.g., macOS) where flash_attn
            # cannot be installed or is not available.
            if getattr(self.model_config, "use_flash_attention", False) and not self._is_flash_attention_available():
                logger.warning(
                    "Flash Attention 2 has been requested but the package 'flash_attn' is not installed. "
                    "Disabling flash attention to continue. To enable, install 'flash-attn' per the Hugging Face docs."
                )
                try:
                    # Mutate config to avoid further attempts to use flash attention
                    self.model_config.use_flash_attention = False
                except Exception:
                    # If model_config is immutable for some reason, continue without changing it;
                    # later checks consult _is_flash_attention_available() as well.
                    pass

            # Initialize accelerator for device management
            self.accelerator = Accelerator()
            
            # Determine device
            if self.model_config.vision_model_device == "auto":
                self.device = self.accelerator.device
            else:
                self.device = torch.device(self.model_config.vision_model_device)
            
            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                self.model_config.vision_model_name
            )
            
            # Load model with appropriate settings
            model_kwargs = {
                "device_map": "auto" if self.model_config.vision_model_device == "auto" else None,
                "torch_dtype": self._get_torch_dtype(),
            }
            
            # Add flash attention if enabled and available
            if self.model_config.use_flash_attention:
                if self._is_flash_attention_available():
                    model_kwargs["_attn_implementation"] = "flash_attention_2"
                    logger.info("Using Flash Attention 2 for faster inference")
                else:
                    logger.warning("Flash Attention 2 requested but not available. Install with: pip install flash-attn")
            
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_config.vision_model_name,
                **model_kwargs
            )
            
            # Move to device if not using device_map
            if self.model_config.vision_model_device != "auto":
                self.model = self.model.to(self.device)
            
            # Set to evaluation mode
            self.model.eval()
            
            logger.info(f"Granite Vision model loaded successfully on device: {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Granite Vision model: {e}")
            raise
    
    def _get_torch_dtype(self):
        """Get appropriate torch data type."""
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map.get(self.model_config.vision_model_dtype, torch.bfloat16)
    
    def _is_flash_attention_available(self) -> bool:
        """Check if Flash Attention 2 is available."""
        try:
            import flash_attn
            return True
        except ImportError:
            return False
    
    def analyze_document(
        self,
        document_path: Union[str, Path],
        image_paths: Optional[List[Path]] = None,
        output_dir: Optional[Path] = None,
        save_results: bool = True
    ) -> VisionResults:
        """Analyze a document using Granite Vision.
        
        Args:
            document_path: Path to the original document
            image_paths: List of paths to document page images
            output_dir: Directory to save results (optional)
            save_results: Whether to save analysis results
            
        Returns:
            VisionResults with analysis results
        """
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
            
            if self.model is None:
                results.add_error("Granite Vision model not initialized")
                results.processing_time = time.time() - start_time
                return results
            
            logger.info(f"Starting vision analysis for: {doc_path}")
            
            # Get document images
            if image_paths is None:
                image_paths = self._extract_document_images(doc_path)
            
            if not image_paths:
                results.add_error("No document images available for analysis")
                results.processing_time = time.time() - start_time
                return results
            
            # Perform different types of analysis
            self._analyze_overall_document(image_paths, results)
            
            if self.config.enable_chart_extraction:
                self._analyze_charts_and_graphs(image_paths, results)
            
            if self.config.enable_table_analysis:
                self._analyze_tables(image_paths, results)
            
            self._analyze_figures_and_images(image_paths, results)
            self._extract_visual_text(image_paths, results)
            self._analyze_layout(image_paths, results)
            
            # Add processing metadata
            self._add_processing_metadata(results)
            
            # Save results if requested
            if save_results and output_dir:
                self._save_vision_results(results, output_dir)
            
            results.processing_time = time.time() - start_time
            logger.info(f"Vision analysis completed in {results.processing_time:.2f}s: {doc_path}")
            
        except Exception as e:
            results.add_error(f"Vision analysis failed: {str(e)}")
            results.processing_time = time.time() - start_time
            logger.error(f"Vision analysis error for {doc_path}: {e}")
        
        return results
    
    def _extract_document_images(self, document_path: Path) -> List[Path]:
        """Extract images from document for vision analysis.
        
        Args:
            document_path: Path to the document
            
        Returns:
            List of paths to extracted page images
        """
        try:
            # For now, this is a placeholder
            # In a real implementation, you would use pdf2image or similar
            # to convert PDF pages to images, or handle existing image files
            
            if document_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
                # Document is already an image
                return [document_path]
            
            elif document_path.suffix.lower() == '.pdf':
                # Would need to implement PDF to image conversion
                logger.warning("PDF to image conversion not implemented. Using placeholder.")
                return []
            
            else:
                logger.warning(f"Unsupported document format for vision analysis: {document_path.suffix}")
                return []
                
        except Exception as e:
            logger.error(f"Error extracting document images: {e}")
            return []
    
    def _analyze_overall_document(self, image_paths: List[Path], results: VisionResults):
        """Analyze overall document content and structure."""
        try:
            if not image_paths:
                return
            
            # Use first page for overall analysis
            first_page = image_paths[0]
            description = self._analyze_single_image(
                first_page,
                self.prompts["document_overview"]
            )
            
            results.document_description = description
            logger.debug("Overall document analysis completed")
            
        except Exception as e:
            results.add_warning(f"Overall document analysis failed: {str(e)}")
    
    def _analyze_charts_and_graphs(self, image_paths: List[Path], results: VisionResults):
        """Analyze charts and graphs in the document."""
        try:
            chart_analyses = []
            
            for i, image_path in enumerate(image_paths):
                # For each page, analyze potential charts
                analysis = self._analyze_single_image(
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
            logger.debug(f"Chart analysis found {len(chart_analyses)} charts")
            
        except Exception as e:
            results.add_warning(f"Chart analysis failed: {str(e)}")
    
    def _analyze_tables(self, image_paths: List[Path], results: VisionResults):
        """Analyze tables in the document."""
        try:
            table_analyses = []
            
            for i, image_path in enumerate(image_paths):
                analysis = self._analyze_single_image(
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
            logger.debug(f"Table analysis found {len(table_analyses)} tables")
            
        except Exception as e:
            results.add_warning(f"Table analysis failed: {str(e)}")
    
    def _analyze_figures_and_images(self, image_paths: List[Path], results: VisionResults):
        """Analyze figures and images in the document."""
        try:
            figure_descriptions = []
            
            for i, image_path in enumerate(image_paths):
                description = self._analyze_single_image(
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
            logger.debug(f"Figure analysis completed for {len(figure_descriptions)} pages")
            
        except Exception as e:
            results.add_warning(f"Figure analysis failed: {str(e)}")
    
    def _extract_visual_text(self, image_paths: List[Path], results: VisionResults):
        """Extract text visible in document images."""
        try:
            extracted_texts = []
            
            for i, image_path in enumerate(image_paths):
                text = self._analyze_single_image(
                    image_path,
                    self.prompts["text_extraction"]
                )
                
                if text:
                    extracted_texts.append(f"Page {i + 1}:\\n{text}")
            
            results.extracted_text = "\\n\\n".join(extracted_texts) if extracted_texts else None
            logger.debug("Visual text extraction completed")
            
        except Exception as e:
            results.add_warning(f"Visual text extraction failed: {str(e)}")
    
    def _analyze_layout(self, image_paths: List[Path], results: VisionResults):
        """Analyze document layout and structure."""
        try:
            layout_info = {}
            
            for i, image_path in enumerate(image_paths):
                layout = self._analyze_single_image(
                    image_path,
                    self.prompts["layout_analysis"]
                )
                
                if layout:
                    layout_info[f"page_{i + 1}"] = {
                        "layout_description": layout,
                        "structure_elements": self._parse_layout_elements(layout),
                    }
            
            results.layout_understanding = layout_info if layout_info else None
            logger.debug("Layout analysis completed")
            
        except Exception as e:
            results.add_warning(f"Layout analysis failed: {str(e)}")
    
    def _analyze_single_image(self, image_path: Path, prompt: str) -> Optional[str]:
        """Analyze a single image with the given prompt.
        
        Args:
            image_path: Path to the image
            prompt: Analysis prompt
            
        Returns:
            Analysis result text
        """
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Prepare conversation
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                },
            ]
            
            # Process inputs
            inputs = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate response
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=self._get_max_tokens_for_prompt(prompt),
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.processor.tokenizer.eos_token_id
                )
            
            # Decode response
            response = self.processor.decode(output[0], skip_special_tokens=True)
            
            # Extract just the generated part
            if "assistant" in response:
                response = response.split("assistant")[-1].strip()
            
            return response
            
        except Exception as e:
            logger.error(f"Error analyzing image {image_path}: {e}")
            return None
    
    def _get_max_tokens_for_prompt(self, prompt: str) -> int:
        """Get appropriate max tokens based on prompt type."""
        if "overview" in prompt or "layout" in prompt:
            return 200
        elif "chart" in prompt or "table" in prompt:
            return 150
        elif "text_extraction" in prompt:
            return 300
        else:
            return 100
    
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
        # This is a simplified extraction - could be enhanced with more sophisticated parsing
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
        # Simplified parsing - could be enhanced with NLP techniques
        elements = []
        
        # Look for common layout indicators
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
    
    def _add_processing_metadata(self, results: VisionResults):
        """Add processing metadata to results."""
        results.model_info = {
            "model_name": self.model_config.vision_model_name,
            "device": str(self.device),
            "dtype": self.model_config.vision_model_dtype,
            "flash_attention": self.model_config.use_flash_attention,
        }
        
        results.processing_metadata = {
            "vision_analysis_enabled": self.config.enable_vision_analysis,
            "chart_extraction_enabled": self.config.enable_chart_extraction,
            "table_analysis_enabled": self.config.enable_table_analysis,
            "analysis_depth": self.config.vision_analysis_depth,
        }
    
    def _save_vision_results(self, results: VisionResults, output_dir: Path):
        """Save vision analysis results to files."""
        try:
            vision_dir = output_dir / "vision_analysis"
            vision_dir.mkdir(exist_ok=True)
            
            # Save complete results
            self.file_handler.save_json(
                results.to_dict(),
                vision_dir / "vision_results.json"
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
            
            logger.info(f"Vision results saved to: {vision_dir}")
            
        except Exception as e:
            results.add_error(f"Failed to save vision results: {str(e)}")
            logger.error(f"Error saving vision results to {output_dir}: {e}")
    
    def cleanup(self):
        """Cleanup resources."""
        try:
            if self.model is not None:
                del self.model
            if self.processor is not None:
                del self.processor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Granite Vision analyzer cleanup completed")
            
        except Exception as e:
            logger.warning(f"Error during cleanup: {e}")