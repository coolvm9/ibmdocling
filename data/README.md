# Data Directory Structure

This directory contains all input and output data for the document processing pipeline.

## Directory Layout

### input/
Store your source documents here for processing. Supported formats:
- PDF files (*.pdf)
- Word documents (*.docx)
- PowerPoint presentations (*.pptx)
- Excel spreadsheets (*.xlsx)
- HTML files (*.html)
- Images (*.png, *.jpg, *.jpeg, *.tiff)
- LaTeX files (*.tex)

### processed/
Contains intermediate processing results from Docling:
- Structured JSON representations
- Markdown conversions
- DocTags format outputs
- Layout analysis results
- Table structure data

### results/
Final analysis results combining Docling and Granite Vision outputs:
- Comprehensive analysis reports
- Visual element interpretations
- Chart and graph data extractions
- Combined document insights
- Summary reports

## Usage Examples

```bash
# Place documents for processing
cp my_document.pdf data/input/

# Run pipeline
python main.py process data/input/my_document.pdf --output data/results/

# View results
ls data/results/my_document/
# → analysis.json
# → report.md  
# → charts/
# → tables/
```

## File Organization

The pipeline automatically organizes outputs by document name:
```
data/
├── results/
│   ├── document1/
│   │   ├── analysis.json
│   │   ├── report.md
│   │   ├── charts/
│   │   └── tables/
│   └── document2/
│       ├── analysis.json
│       └── report.md
```

## Cleanup

Intermediate files in `processed/` can be safely deleted after successful pipeline completion.
Results in `results/` contain the final outputs you'll typically want to preserve.