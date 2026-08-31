import pandas as pd
import numpy as np
import requests
import time
import re
import logging
from scipy import stats
import matplotlib.pyplot as plt

GENE_SEARCH_RADIUS = 10000
DEDUP_THRESHOLD = 1000
SEQ_PREFIX_LENGTH = 6
API_REQUEST_DELAY = 0.34

def get_insertion_point(row, after):
    """
    Calculate the insertion point coordinate from BLAST alignment.

    For 'after' sequences, the insertion point is the minimum coordinate. 
    For 'before' sequences, it is the maximum coordinate.

    Parameters
    row : pandas.Series
        A row from BLAST DataFrame containing 'sstart' and 'send' columns.
    after : bool
        True for sequences AFTER insertion point.
        False for sequences BEFORE insertion point.

    Returns
    int
        Coordinate of the insertion point.
    """
    if after:
        return min(row['sstart'], row['send'])
    else:
        return max(row['sstart'], row['send'])

def load_blast_data(filename, after):
    """
    Load BLAST results and add insertion point coordinates.
    
    Parameters
    
    filename : str
        Path to BLAST output file in TSV format (no header)
    after : bool
        True for sequences AFTER insertion point (uses min(sstart, send))
        False for sequences BEFORE insertion point (uses max(sstart, send))
    
    Returns
    
    pd.DataFrame
        DataFrame with columns: qseqid, sseqid, qstart, qend, sstart, send, evalue, insertion_point
        For each qseqid, only the best hit (lowest evalue) is kept.
    """
    df = pd.read_csv(filename, header=None, sep='\t')
    df.columns = ['qseqid', 'sseqid', 'qstart', 'qend', 'sstart', 'send', 'evalue']
    df = df.sort_values(by=['evalue']).groupby('qseqid').first().reset_index()
    df['insertion_point'] = df.apply(lambda row: get_insertion_point(row, after), axis=1)
    return df

def load_annotation(filename):
    """
    Load GTF annotation file into a DataFrame.

    Reads a GTF file (Gene Transfer Format).
    Column names are assigned according to GTF specification.

    Parameters
    
    filename : str
        Path to GTF annotation file.

    Returns
    
    pd.DataFrame
        DataFrame with columns:
        chr, data_base, type, start, end, score, strand, frame, info.
    """
    df = pd.read_csv(filename, sep='\t', header=None)
    df.columns = ['chr', 'data_base', 'type', 'start', 'end', 'score', 'strand', 'frame', 'info']
    return df

def find_nearest_gene(row, after, inside, ann):
    """
    Find the nearest gene(s) to the insertion point.

    For 'inside' mode, finds genes that contain the insertion point.
    For 'outside' mode, finds genes within GENE_SEARCH_RADIUS of the insertion point.

    Parameters
    
    row : pandas.Series
        A row from BLAST DataFrame containing 'sseqid' and 'insertion_point' columns.
    after : bool
        True for sequences AFTER insertion point.
    inside : bool
        True to find genes containing the insertion point.
        False to find genes within GENE_SEARCH_RADIUS (distance > 0 and <= radius).
    ann : pd.DataFrame
        GTF annotation DataFrame.

    Returns
    str or None
        Gene IDs (FBgnXXXXX) separated by ';' if genes are found,
        None if no genes are found on the chromosome.
    """
    chromosome=row['sseqid']
    
    insertion_point = row['insertion_point']
    
    genes_chr = ann[(ann['chr']==chromosome) & (ann['type']=='gene')].copy()
    
    if genes_chr.empty:
        return None
        
    def calc_dist(gene_start, gene_end, insertion_point):
        if gene_start >= insertion_point:
            return gene_start - insertion_point 
        elif gene_end <= insertion_point:
            return insertion_point - gene_end
        else:
            return 0

    def function(g):
        return calc_dist(g['start'], g['end'], insertion_point)

    genes_chr['distance'] = genes_chr.apply(function, axis = 1)

    if inside: 
        nearby_genes = genes_chr[(genes_chr['distance'] == 0)]
    else:
        nearby_genes = genes_chr[(genes_chr['distance'] > 0) & (genes_chr['distance'] <= GENE_SEARCH_RADIUS)]
    
    if nearby_genes.empty:
        return None
    else:
        return ';'.join(nearby_genes['info'].tolist())

def deduplicate_by_proximity(df, max_dist=DEDUP_THRESHOLD):
    """
    Remove duplicate entries based on proximity of insertion points.

    Groups records by (seq_prefix, gene_near) and keeps only those
    that are more than max_dist apart from each other.

    Parameters
    df : pd.DataFrame
        DataFrame with columns: 'seq_prefix', 'gene_near', 'insertion_point'.
    max_dist : int
        Minimum distance between insertion points to keep both records.
        Defaults to DEDUP_THRESHOLD (global constant).

    Returns
    pd.DataFrame
        Filtered DataFrame with duplicates removed.
        Records with same seq_prefix and gene_near are kept only if their
        insertion points are more than max_dist apart.
    """
    to_keep = []
    
    df_temp = df.copy()
    df_temp['gene_near'] = df_temp['gene_near'].fillna('NO_GENE')  
    df_temp['gene_near'] = df_temp['gene_near'].replace('', 'NO_GENE')
    
    grouped = df_temp.groupby(['seq_prefix', 'gene_near'])
    
    for (prefix, gene), group in grouped:
        if len(group) == 1:
            to_keep.append(group.index[0])
        else:
            group_sorted = group.sort_values('insertion_point')
            prev_point = None
            for idx, row in group_sorted.iterrows():
                if prev_point is None or (row['insertion_point'] - prev_point) > max_dist:
                    to_keep.append(idx)
                    prev_point = row['insertion_point']
    
    return df.loc[to_keep]  

def add_gene_info_from_flybase(df, output_filename, delay=API_REQUEST_DELAY):
    """
    Add FlyBase gene annotations via API.

    Splits gene IDs (separated by ';'), expands rows for multiple genes,
    and fetches annotations from FlyBase API.

    Parameters
   
    df : pd.DataFrame
        DataFrame with 'gene_near' column containing gene IDs separated by ';'.
    output_filename : str
        Path to save the annotated results as CSV.
    delay : float, optional
        Delay in seconds between API requests to avoid rate limiting.
        Defaults to API_REQUEST_DELAY (global constant).

    """
    df['gene_near'] = df['gene_near'].str.split(';')
    new_rows = []
    
    for _, row in df.iterrows():
        data_part = row[:-1]
    
        genes = row.iloc[-1]
    
        if pd.isna(genes):
            new_rows.append(list(data_part) + [np.nan])
            continue
        
        genes_list = genes.split()
        
        if len(genes_list) == 1:
            new_rows.append(list(data_part) + genes_list)
        else:
            gene1 = genes_list[0]
            new_rows.append(list(data_part) + [gene1])
            for gene in genes_list[1:]:
                new_rows.append([np.nan]*len(data_part) + [gene])
    
    df_expanded = pd.DataFrame(new_rows, columns=list(df.columns[:-1]) + ['Single_Gene'])

    df_expanded['Gene_Info'] = None
    gene_cache = {}
    for index, row in df_expanded.iterrows():
        gene_id = row['Single_Gene']
        
        if pd.isna(gene_id):
            continue
    
        elif gene_id in gene_cache:
            df_expanded.at[index, 'Gene_Info'] = gene_cache[gene_id]
            continue
        
        try:
            response = requests.get(
                f"https://api.flybase.org/api/v1.0/gene/summaries/auto/{gene_id}",
                headers={"accept": "application/json"}
            )
            if response.status_code == 200:
                df_expanded.at[index, 'Gene_Info'] = response.json()
                gene_cache[gene_id] = response.json()
            else:
                print(f"API error for gene {gene_id}. {response.status_code}")
        except Exception as e:
            print(f"Error fetching data for gene {gene_id}: {e}")
        time.sleep(delay)
    
    df_expanded.to_csv(output_filename, index=False, na_rep=' ')

def main():
    """
    Main pipeline for annotating genes near transposon insertions.

    Workflow:
    1. Load BLAST results (after and before insertion) and GTF annotation.
    2. Find nearest genes for each insertion (inside and outside).
    3. Combine before/after results and remove duplicates.
    4. Fetch FlyBase annotations via API and save results.
    """
    # Load data
    annotation = load_annotation("dmel-all-r6.63.gtf")
    
    # For agn dataset, use: result_agn_after.txt / result_agn_before.txt
    blast_after = load_blast_data("result_cs_after.txt", after=True) #result_agn_after.txt
    blast_before = load_blast_data("result_cs_before.txt", after=False) #result_agn_before.txt

    # Create copies for different analyses
    after_genes_inside = blast_after.copy()
    after_genes_outside = blast_after.copy()
    before_genes_inside = blast_before.copy()
    before_genes_outside = blast_before.copy()

     # Find genes INSIDE and OUTSIDE insertions
    after_genes_inside['gene_near'] = after_genes_inside.apply(
        lambda row: find_nearest_gene(row, after=True, inside=True, ann=annotation), 
        axis=1
    )
    after_genes_outside['gene_near'] = after_genes_outside.apply(
        lambda row: find_nearest_gene(row, after=True, inside=False, ann=annotation), 
        axis=1
    )
    before_genes_inside['gene_near'] = before_genes_inside.apply(
        lambda row: find_nearest_gene(row, after=False, inside=True, ann=annotation), 
        axis=1)
    before_genes_outside['gene_near'] = before_genes_outside.apply(
        lambda row: find_nearest_gene(row, after=False, inside=False, ann=annotation), 
        axis=1
    )

    #Combine BEFORE and AFTER results
    before_genes_outside['seq_prefix'] = before_genes_outside['qseqid'].str[:SEQ_PREFIX_LENGTH]
    after_genes_outside['seq_prefix'] = after_genes_outside['qseqid'].str[:SEQ_PREFIX_LENGTH]
    out_combined = pd.concat([before_genes_outside, after_genes_outside], ignore_index=True)

    genes_out = deduplicate_by_proximity(out_combined)
    genes_out = genes_out.drop(columns=['seq_prefix', 'insertion_point'])
    
    before_genes_inside['seq_prefix'] = before_genes_inside['qseqid'].str[:SEQ_PREFIX_LENGTH]
    after_genes_inside['seq_prefix'] = after_genes_inside['qseqid'].str[:SEQ_PREFIX_LENGTH]
    in_combined = pd.concat([before_genes_inside, after_genes_inside], ignore_index=True)

    genes_in = deduplicate_by_proximity(in_combined)
    genes_in = genes_in.drop(columns=['seq_prefix', 'insertion_point'])
    
    #Fetching gene information
    add_gene_info_from_flybase(genes_in, 'cs_genes_inside_annotated.csv')
    add_gene_info_from_flybase(genes_out, 'cs_genes_outside_annotated.csv')

if __name__ == "__main__":
    main()

