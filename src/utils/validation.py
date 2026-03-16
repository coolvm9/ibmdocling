"""
Validation utilities for the document processing pipeline.

Provides input validation, format checking, and data integrity verification
for documents and processing parameters.
"""

import os
import logging
import mimetypes
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Tuple
from dataclasses import dataclass

from PIL import Image
import magic

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of document validation."""
    
    is_valid: bool
    file_path: Path
    file_type: Optional[str] = None
    file_size: Optional[int] = None
    mime_type: Optional[str] = None
    errors: List[str] = None
    warnings: List[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []
        if self.metadata is None:
            self.metadata = {}
    
    def add_error(self, message: str):
        """Add an error message."""
        self.errors.append(message)
        self.is_valid = False
    
    def add_warning(self, message: str):
        """Add a warning message."""
        self.warnings.append(message)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "is_valid": self.is_valid,
            "file_path": str(self.file_path),
            "file_type": self.file_type,
            "file_size": self.file_size,
            "mime_type": self.mime_type,
            "errors": self.errors,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }


class DocumentValidator:
    """Validates documents for processing pipeline."""
    
    # Maximum file sizes (in bytes)
    MAX_FILE_SIZES = {
        'pdf': 100 * 1024 * 1024,      # 100 MB
        'docx': 50 * 1024 * 1024,      # 50 MB
        'pptx': 100 * 1024 * 1024,     # 100 MB
        'xlsx': 50 * 1024 * 1024,      # 50 MB
        'html': 10 * 1024 * 1024,      # 10 MB
        'image': 20 * 1024 * 1024,     # 20 MB per image
        'text': 5 * 1024 * 1024,       # 5 MB
        'default': 100 * 1024 * 1024,  # 100 MB default
    }
    
    # Minimum file sizes (in bytes) - to detect empty/corrupted files
    MIN_FILE_SIZES = {
        'pdf': 100,        # PDF header is ~100 bytes minimum
        'docx': 1000,      # ZIP structure requires minimum size
        'pptx': 1000,      # ZIP structure requires minimum size
        'xlsx': 1000,      # ZIP structure requires minimum size
        'html': 10,        # Minimal HTML structure
        'image': 100,      # Image headers require minimum size
        'text': 1,         # Text can be very small
        'default': 1,      # Default minimum
    }
    
    # Supported MIME types
    SUPPORTED_MIME_TYPES = {
        'application/pdf',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'application/vnd.openxmlformats-officedocument.presentationml.presentation',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        'text/html',
        'application/xhtml+xml',
        'text/plain',
        'image/png',
        'image/jpeg',
        'image/tiff',
        'image/bmp',
        'image/gif',
        'image/webp',
        'application/x-tex',
        'text/markdown',
    }
    
    # File extensions to type mapping
    EXTENSION_TYPES = {
        '.pdf': 'pdf',
        '.docx': 'docx',
        '.pptx': 'pptx',
        '.xlsx': 'xlsx',
        '.html': 'html',
        '.htm': 'html',
        '.txt': 'text',
        '.md': 'text',
        '.tex': 'text',
        '.png': 'image',
        '.jpg': 'image',
        '.jpeg': 'image',
        '.tiff': 'image',
        '.tif': 'image',
        '.bmp': 'image',
        '.gif': 'image',
        '.webp': 'image',
    }
    
    def __init__(self):
        """Initialize document validator."""
        # Initialize magic for file type detection
        try:
            self.magic_mime = magic.Magic(mime=True)
            self.magic_description = magic.Magic()
            self.has_magic = True
        except Exception as e:
            logger.warning(f"python-magic not available: {e}")
            self.has_magic = False
        
        logger.info("DocumentValidator initialized")
    
    def validate_document(
        self,
        file_path: Union[str, Path],
        check_content: bool = True,
        max_size_override: Optional[int] = None
    ) -> ValidationResult:
        """Validate a document for processing.
        
        Args:
            file_path: Path to the document
            check_content: Whether to perform content validation
            max_size_override: Override maximum file size (bytes)
            
        Returns:
            ValidationResult with validation details
        """
        path = Path(file_path)
        result = ValidationResult(is_valid=True, file_path=path)
        
        try:
            # Check if file exists and is readable
            if not self._check_file_exists(path, result):
                return result
            
            # Get file statistics
            self._get_file_stats(path, result)
            
            # Validate file extension
            self._validate_extension(path, result)
            
            # Validate file size
            max_size = max_size_override or self._get_max_size(result.file_type)
            self._validate_file_size(path, result, max_size)
            
            # Detect MIME type
            self._detect_mime_type(path, result)
            
            # Content validation if requested and file is valid so far
            if check_content and result.is_valid:
                self._validate_content(path, result)
            
            # Additional security checks
            self._security_checks(path, result)
            
        except Exception as e:
            result.add_error(f"Validation failed with exception: {str(e)}")
            logger.error(f"Validation error for {path}: {e}")
        
        # Log validation result
        if result.is_valid:
            logger.info(f"Document validation passed: {path}")
        else:
            logger.warning(f"Document validation failed: {path}, errors: {result.errors}")
        
        return result
    
    def validate_batch(
        self,
        file_paths: List[Union[str, Path]],
        check_content: bool = True
    ) -> List[ValidationResult]:
        """Validate multiple documents.
        
        Args:
            file_paths: List of file paths to validate
            check_content: Whether to perform content validation
            
        Returns:
            List of ValidationResult objects
        """
        results = []
        
        for file_path in file_paths:
            try:
                result = self.validate_document(file_path, check_content)
                results.append(result)
            except Exception as e:
                error_result = ValidationResult(
                    is_valid=False,
                    file_path=Path(file_path)
                )
                error_result.add_error(f"Batch validation error: {str(e)}")
                results.append(error_result)
        
        # Summary logging
        valid_count = sum(1 for r in results if r.is_valid)
        total_count = len(results)
        logger.info(f"Batch validation complete: {valid_count}/{total_count} files valid")
        
        return results
    
    def get_validation_summary(self, results: List[ValidationResult]) -> Dict[str, Any]:
        """Generate summary of validation results.
        
        Args:
            results: List of validation results
            
        Returns:
            Summary dictionary
        """
        valid_files = [r for r in results if r.is_valid]
        invalid_files = [r for r in results if not r.is_valid]
        
        # Group by file type
        type_counts = {}
        for result in valid_files:
            file_type = result.file_type or 'unknown'
            type_counts[file_type] = type_counts.get(file_type, 0) + 1
        
        # Collect all errors and warnings
        all_errors = []
        all_warnings = []
        for result in results:
            all_errors.extend(result.errors)
            all_warnings.extend(result.warnings)
        
        return {
            'total_files': len(results),
            'valid_files': len(valid_files),
            'invalid_files': len(invalid_files),
            'valid_percentage': len(valid_files) / len(results) * 100 if results else 0,
            'files_by_type': type_counts,
            'total_errors': len(all_errors),
            'total_warnings': len(all_warnings),
            'error_messages': all_errors,
            'warning_messages': all_warnings,
            'invalid_file_paths': [str(r.file_path) for r in invalid_files],
        }
    
    def _check_file_exists(self, path: Path, result: ValidationResult) -> bool:
        """Check if file exists and is readable."""
        if not path.exists():
            result.add_error(f"File does not exist: {path}")
            return False
        
        if not path.is_file():
            result.add_error(f"Path is not a file: {path}")
            return False
        
        if not os.access(path, os.R_OK):
            result.add_error(f"File is not readable: {path}")
            return False
        
        return True
    
    def _get_file_stats(self, path: Path, result: ValidationResult):
        """Get file statistics."""
        try:
            stats = path.stat()
            result.file_size = stats.st_size
            result.metadata.update({
                'created_time': stats.st_ctime,
                'modified_time': stats.st_mtime,
                'permissions': oct(stats.st_mode)[-3:],
            })
        except Exception as e:
            result.add_error(f"Could not get file statistics: {e}")
    
    def _validate_extension(self, path: Path, result: ValidationResult):
        """Validate file extension."""
        extension = path.suffix.lower()
        
        if not extension:
            result.add_warning("File has no extension")
            result.file_type = 'unknown'
            return
        
        if extension not in self.EXTENSION_TYPES:
            result.add_error(f"Unsupported file extension: {extension}")
            result.file_type = 'unsupported'
            return
        
        result.file_type = self.EXTENSION_TYPES[extension]
    
    def _validate_file_size(self, path: Path, result: ValidationResult, max_size: int):
        """Validate file size."""
        if result.file_size is None:
            return
        
        file_type = result.file_type or 'default'
        min_size = self.MIN_FILE_SIZES.get(file_type, self.MIN_FILE_SIZES['default'])
        
        if result.file_size < min_size:
            result.add_error(f"File too small ({result.file_size} bytes, minimum {min_size})")
        
        if result.file_size > max_size:
            size_mb = result.file_size / (1024 * 1024)
            max_mb = max_size / (1024 * 1024)
            result.add_error(f"File too large ({size_mb:.1f} MB, maximum {max_mb:.1f} MB)")
    
    def _detect_mime_type(self, path: Path, result: ValidationResult):
        """Detect and validate MIME type."""
        # Try python-magic first (more accurate)
        if self.has_magic:
            try:
                mime_type = self.magic_mime.from_file(str(path))
                result.mime_type = mime_type
            except Exception as e:
                logger.debug(f"Magic MIME detection failed for {path}: {e}")
        
        # Fallback to mimetypes module
        if not result.mime_type:
            mime_type, _ = mimetypes.guess_type(str(path))
            result.mime_type = mime_type
        
        # Validate MIME type
        if result.mime_type and result.mime_type not in self.SUPPORTED_MIME_TYPES:
            result.add_warning(f"MIME type may not be fully supported: {result.mime_type}")
    
    def _validate_content(self, path: Path, result: ValidationResult):
        """Validate file content based on file type."""
        file_type = result.file_type
        
        try:
            if file_type == 'pdf':
                self._validate_pdf_content(path, result)
            elif file_type == 'image':
                self._validate_image_content(path, result)
            elif file_type in ['docx', 'pptx', 'xlsx']:
                self._validate_office_content(path, result)
            elif file_type == 'html':
                self._validate_html_content(path, result)
            elif file_type == 'text':
                self._validate_text_content(path, result)
                
        except Exception as e:
            result.add_warning(f"Content validation failed: {e}")
    
    def _validate_pdf_content(self, path: Path, result: ValidationResult):
        """Validate PDF file content."""
        # Check PDF magic number
        with open(path, 'rb') as f:
            header = f.read(5)
            if not header.startswith(b'%PDF-'):
                result.add_error("Invalid PDF file: Missing PDF header")
                return
        
        # Try to get PDF metadata using a lightweight approach
        try:
            # This is a basic check - could be enhanced with PyPDF2 or similar
            with open(path, 'rb') as f:
                content = f.read(1024)  # Read first 1KB
                if b'%%EOF' not in content:
                    # Check end of file for EOF marker
                    f.seek(-100, 2)  # Seek to near end
                    tail_content = f.read()
                    if b'%%EOF' not in tail_content:
                        result.add_warning("PDF may be truncated or corrupted")
        except Exception as e:
            result.add_warning(f"PDF content check failed: {e}")
    
    def _validate_image_content(self, path: Path, result: ValidationResult):
        """Validate image file content."""
        try:
            with Image.open(path) as img:
                # Check if image can be opened
                img.verify()
                
                # Get image metadata
                result.metadata.update({
                    'image_format': img.format,
                    'image_mode': img.mode,
                    'image_size': img.size,
                })
                
                # Check for reasonable dimensions
                width, height = img.size
                if width < 10 or height < 10:
                    result.add_warning("Image dimensions are very small")
                elif width > 10000 or height > 10000:
                    result.add_warning("Image dimensions are very large")
                    
        except Exception as e:
            result.add_error(f"Invalid image file: {e}")
    
    def _validate_office_content(self, path: Path, result: ValidationResult):
        """Validate Microsoft Office document content."""
        # Office documents are ZIP files
        import zipfile
        
        try:
            with zipfile.ZipFile(path, 'r') as zip_file:
                # Check for required files
                files = zip_file.namelist()
                
                # All Office docs should have these
                required_files = ['[Content_Types].xml']
                for req_file in required_files:
                    if req_file not in files:
                        result.add_warning(f"Missing required file: {req_file}")
                
                # Check for specific document types
                if result.file_type == 'docx' and 'word/document.xml' not in files:
                    result.add_warning("Missing Word document content")
                elif result.file_type == 'pptx' and not any('ppt/slides/' in f for f in files):
                    result.add_warning("Missing PowerPoint slide content")
                elif result.file_type == 'xlsx' and not any('xl/worksheets/' in f for f in files):
                    result.add_warning("Missing Excel worksheet content")
                    
        except zipfile.BadZipFile:
            result.add_error("Invalid Office document: Not a valid ZIP file")
        except Exception as e:
            result.add_warning(f"Office document validation failed: {e}")
    
    def _validate_html_content(self, path: Path, result: ValidationResult):
        """Validate HTML file content."""
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read(1024)  # Read first 1KB
                
                # Basic HTML checks
                content_lower = content.lower()
                if '<html' not in content_lower and '<!doctype' not in content_lower:
                    result.add_warning("File may not be valid HTML (missing HTML tag or DOCTYPE)")
                    
        except Exception as e:
            result.add_warning(f"HTML validation failed: {e}")
    
    def _validate_text_content(self, path: Path, result: ValidationResult):
        """Validate text file content."""
        try:
            # Try to read as UTF-8
            with open(path, 'r', encoding='utf-8') as f:
                f.read(100)  # Try to read first 100 characters
                result.metadata['encoding'] = 'utf-8'
        except UnicodeDecodeError:
            try:
                # Try other encodings
                with open(path, 'r', encoding='latin-1') as f:
                    f.read(100)
                result.metadata['encoding'] = 'latin-1'
                result.add_warning("File is not UTF-8 encoded")
            except Exception:
                result.add_warning("Text file encoding could not be determined")
    
    def _security_checks(self, path: Path, result: ValidationResult):
        """Perform security-related checks."""
        # Check for suspicious file names
        suspicious_patterns = [
            '.exe',
            '.bat',
            '.cmd',
            '.com',
            '.scr',
            '.vbs',
            '.js',
            '.jar',
        ]
        
        filename = path.name.lower()
        for pattern in suspicious_patterns:
            if pattern in filename:
                result.add_warning(f"Potentially suspicious filename pattern: {pattern}")
        
        # Check file size for zip bombs (for Office documents)
        if result.file_type in ['docx', 'pptx', 'xlsx'] and result.file_size:
            # If file is suspiciously small but claims to be an office document
            if result.file_size < 1000:
                result.add_warning("Office document is suspiciously small")
    
    def _get_max_size(self, file_type: Optional[str]) -> int:
        """Get maximum file size for file type."""
        if not file_type:
            return self.MAX_FILE_SIZES['default']
        return self.MAX_FILE_SIZES.get(file_type, self.MAX_FILE_SIZES['default'])