# gene_annotation_near_transposon_insertions
Pipeline for identifying and annotating genes near transposon insertion sites  in Drosophila melanogaster using BLAST results and FlyBase API.

## Requirements
- Python 3.8+
- pandas, numpy, scipy, requests

## Usage
```bash
python annotate_insertions.py

## Input
BLAST results: result_cs_after.txt, result_cs_before.txt

GTF annotation: dmel-all-r6.63.gtf

## Output
cs_genes_inside_annotated.csv

cs_genes_outside_annotated.csv
