"""
File handling utilities for the document processing pipeline.

Provides robust file operations, format detection, and I/O management
for various document types.
"""

import os
import shutil
import mimetypes
import hashlib
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Iterator, Tuple
from dataclasses import dataclass
import json

logger = logging.getLogger(__name__)


@dataclass
class FileMetadata:
    """Metadata information for processed files."""
    
    path: Path
    size: int
    mime_type: Optional[str]
    extension: str
    checksum: str
    created_time: float
    modified_time: float
    is_readable: bool = True
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary."""
        return {
            "path": str(self.path),
            "size": self.size,
            "mime_type": self.mime_type,
            "extension": self.extension,
            "checksum": self.checksum,
            "created_time": self.created_time,
            "modified_time": self.modified_time,
            "is_readable": self.is_readable,
            "error_message": self.error_message,
        }


class FileHandler:
    """Handles file operations for the document processing pipeline."""
    
    # Supported file extensions mapped to their types
    SUPPORTED_EXTENSIONS = {
        # Document formats
        '.pdf': 'document',
        '.docx': 'document',
        '.doc': 'document',
        '.pptx': 'presentation',
        '.ppt': 'presentation',
        '.xlsx': 'spreadsheet',
        '.xls': 'spreadsheet',
        '.html': 'web',
        '.htm': 'web',
        '.txt': 'text',
        '.rtf': 'document',
        '.odt': 'document',
        '.odp': 'presentation',
        '.ods': 'spreadsheet',
        
        # Image formats
        '.png': 'image',
        '.jpg': 'image',
        '.jpeg': 'image',
        '.tiff': 'image',
        '.tif': 'image',
        '.bmp': 'image',
        '.gif': 'image',
        '.webp': 'image',
        
        # Other formats
        '.tex': 'latex',
        '.md': 'markdown',
        '.json': 'data',
        '.xml': 'data',
        '.csv': 'data',
    }
    
    def __init__(self, base_dir: Optional[Path] = None):
        """Initialize file handler.
        
        Args:
            base_dir: Base directory for relative path operations
        """
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.base_dir.mkdir(exist_ok=True, parents=True)
        
        # Initialize mimetypes
        mimetypes.init()
        logger.info(f"FileHandler initialized with base directory: {self.base_dir}")
    
    def get_file_metadata(self, file_path: Union[str, Path]) -> FileMetadata:
        """Get comprehensive metadata for a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            FileMetadata object with file information
        """
        path = Path(file_path)
        
        try:
            # Get file stats
            stats = path.stat()
            
            # Get MIME type
            mime_type, _ = mimetypes.guess_type(str(path))
            
            # Calculate checksum
            checksum = self._calculate_checksum(path)
            
            # Check readability
            is_readable = os.access(path, os.R_OK)
            
            return FileMetadata(
                path=path,
                size=stats.st_size,
                mime_type=mime_type,
                extension=path.suffix.lower(),
                checksum=checksum,
                created_time=stats.st_ctime,
                modified_time=stats.st_mtime,
                is_readable=is_readable
            )
            
        except Exception as e:
            logger.error(f"Error getting metadata for {path}: {e}")
            return FileMetadata(
                path=path,
                size=0,
                mime_type=None,
                extension=path.suffix.lower(),
                checksum="",
                created_time=0.0,
                modified_time=0.0,
                is_readable=False,
                error_message=str(e)
            )
    
    def is_supported_format(self, file_path: Union[str, Path]) -> bool:
        """Check if file format is supported.
        
        Args:
            file_path: Path to the file
            
        Returns:
            True if format is supported, False otherwise
        """
        extension = Path(file_path).suffix.lower()
        return extension in self.SUPPORTED_EXTENSIONS
    
    def get_file_type(self, file_path: Union[str, Path]) -> Optional[str]:
        """Get the file type category.
        
        Args:
            file_path: Path to the file
            
        Returns:
            File type category or None if unsupported
        """
        extension = Path(file_path).suffix.lower()
        return self.SUPPORTED_EXTENSIONS.get(extension)
    
    def find_documents(
        self,
        directory: Union[str, Path],
        formats: Optional[List[str]] = None,
        recursive: bool = True
    ) -> Iterator[Tuple[Path, FileMetadata]]:
        """Find documents in a directory.
        
        Args:
            directory: Directory to search
            formats: List of file extensions to include (e.g., ['pdf', 'docx'])
            recursive: Whether to search subdirectories
            
        Yields:
            Tuples of (file_path, metadata)
        """
        search_dir = Path(directory)
        
        if not search_dir.exists():
            logger.warning(f"Directory not found: {search_dir}")
            return
        
        # Convert formats to extensions if provided
        target_extensions = set()
        if formats:
            for fmt in formats:
                ext = f".{fmt.lower().lstrip('.')}"
                target_extensions.add(ext)
        else:
            target_extensions = set(self.SUPPORTED_EXTENSIONS.keys())
        
        # Search pattern
        pattern = "**/*" if recursive else "*"
        
        for file_path in search_dir.glob(pattern):
            if not file_path.is_file():
                continue
                
            if file_path.suffix.lower() not in target_extensions:
                continue
            
            metadata = self.get_file_metadata(file_path)
            
            if metadata.is_readable:
                logger.debug(f"Found document: {file_path}")
                yield file_path, metadata
            else:
                logger.warning(f"Skipping unreadable file: {file_path}")
    
    def create_output_directory(
        self,
        base_path: Union[str, Path],
        document_name: str,
        timestamp: bool = False
    ) -> Path:
        """Create organized output directory structure.
        
        Args:
            base_path: Base output directory
            document_name: Name of the document being processed
            timestamp: Whether to include timestamp in directory name
            
        Returns:
            Path to the created output directory
        """
        base = Path(base_path)
        
        # Clean document name for filesystem
        clean_name = self._clean_filename(document_name)
        
        # Add timestamp if requested
        if timestamp:
            import datetime
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            dir_name = f"{clean_name}_{ts}"
        else:
            dir_name = clean_name
        
        output_dir = base / dir_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (output_dir / "charts").mkdir(exist_ok=True)
        (output_dir / "tables").mkdir(exist_ok=True)
        (output_dir / "images").mkdir(exist_ok=True)
        (output_dir / "intermediate").mkdir(exist_ok=True)
        
        logger.info(f"Created output directory: {output_dir}")
        return output_dir
    
    def save_json(self, data: Dict[str, Any], file_path: Union[str, Path]) -> bool:
        """Save data as JSON file.
        
        Args:
            data: Data to save
            file_path: Output file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            path = Path(file_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"JSON saved to: {path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving JSON to {file_path}: {e}")
            return False
    
    def save_text(self, content: str, file_path: Union[str, Path]) -> bool:
        """Save text content to file.
        
        Args:
            content: Text content to save
            file_path: Output file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            path = Path(file_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            logger.info(f"Text saved to: {path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving text to {file_path}: {e}")
            return False
    
    def copy_file(
        self,
        src_path: Union[str, Path],
        dst_path: Union[str, Path],
        create_dirs: bool = True
    ) -> bool:
        """Copy file to destination.
        
        Args:
            src_path: Source file path
            dst_path: Destination file path
            create_dirs: Whether to create destination directories
            
        Returns:
            True if successful, False otherwise
        """
        try:
            src = Path(src_path)
            dst = Path(dst_path)
            
            if not src.exists():
                logger.error(f"Source file not found: {src}")
                return False
            
            if create_dirs:
                dst.parent.mkdir(parents=True, exist_ok=True)
            
            shutil.copy2(src, dst)
            logger.info(f"Copied: {src} -> {dst}")
            return True
            
        except Exception as e:
            logger.error(f"Error copying file {src_path} to {dst_path}: {e}")
            return False
    
    def cleanup_temp_files(self, temp_dir: Union[str, Path]) -> bool:
        """Clean up temporary files and directories.
        
        Args:
            temp_dir: Temporary directory to clean
            
        Returns:
            True if successful, False otherwise
        """
        try:
            path = Path(temp_dir)
            if path.exists():
                shutil.rmtree(path)
                logger.info(f"Cleaned up temporary directory: {path}")
            return True
            
        except Exception as e:
            logger.error(f"Error cleaning up {temp_dir}: {e}")
            return False
    
    def get_file_size_human(self, file_path: Union[str, Path]) -> str:
        """Get human-readable file size.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Human-readable file size (e.g., "1.5 MB")
        """
        try:
            size = Path(file_path).stat().st_size
            return self._format_bytes(size)
        except Exception:
            return "Unknown"
    
    def _calculate_checksum(self, file_path: Path) -> str:
        """Calculate SHA-256 checksum of file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            SHA-256 checksum as hex string
        """
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.warning(f"Could not calculate checksum for {file_path}: {e}")
            return ""
    
    def _clean_filename(self, filename: str) -> str:
        """Clean filename for filesystem compatibility.
        
        Args:
            filename: Original filename
            
        Returns:
            Cleaned filename
        """
        import re
        
        # Remove file extension if present
        name = Path(filename).stem
        
        # Replace invalid characters
        cleaned = re.sub(r'[<>:"/\\|?*]', '_', name)
        
        # Remove multiple underscores and trim
        cleaned = re.sub(r'_+', '_', cleaned).strip('_')
        
        # Ensure not empty
        if not cleaned:
            cleaned = "document"
        
        # Limit length
        if len(cleaned) > 50:
            cleaned = cleaned[:50]
        
        return cleaned
    
    def _format_bytes(self, bytes_value: int) -> str:
        """Format bytes as human-readable string.
        
        Args:
            bytes_value: Size in bytes
            
        Returns:
            Formatted size string
        """
        units = ['B', 'KB', 'MB', 'GB', 'TB']
        size = float(bytes_value)
        
        for unit in units:
            if size < 1024.0:
                if unit == 'B':
                    return f"{int(size)} {unit}"
                else:
                    return f"{size:.1f} {unit}"
            size /= 1024.0
        
        return f"{size:.1f} PB"