# Code implementation of VISTA



This repository is the official implementation of **VISTA** for few-shot hypergraph node classification. VISTA combines **Incidence-Risk Diagnosis (IRD)** and **Credibility-Mass Repair (CMR)** training branch.

## Requirements



We recommend Python 3.10 or later.

```
conda create -n vista python=3.10 -y
conda activate vista
```



Install a PyTorch build that matches your CPU/CUDA environment, and then install the remaining dependencies:

```
pip install -r requirements.txt
```



The main dependencies are:

```text
torch>=2.1,<3.0
torch-geometric>=2.3,<3.0
numpy>=1.24,<3.0
scikit-learn>=1.3,<2.0
```



### Benchmark datasets



| Name          | Command name               | # of nodes | # of hyperedges | # of classes | # of features |
| ------------- | -------------------------- | ---------- | --------------- | ------------ | ------------- |
| Cora          | `cora`                     | 2,708      | 1,579           | 7            | 1,433         |
| CiteSeer      | `citeseer`                 | 3,312      | 1,079           | 6            | 3,703         |
| PubMed        | `pubmed`                   | 19,717     | 7,963           | 3            | 500           |
| Coauthor-Cora | `coauthor_cora`            | 2,708      | 1,072           | 7            | 1,433         |
| Coauthor-DBLP | `coauthor_dblp`            | 41,302     | 22,363          | 6            | 1,425         |
| Cora-ML-Cite  | `cora_ml_cocitation`       | 2,995      | 1,691           | 7            | 2,879         |
| DBLP-Cite     | `dblp_citation_cocitation` | 17,716     | 12,723          | 4            | 1,639         |
| Amazon        | `amazon`                   | 22,299     | 2,090           | 5            | 111           |
| ModelNet40    | `ModelNet40`               | 12,311     | 12,311          | 40           | 100           |
| NTU2012       | `NTU2012`                  | 2,012      | 2,012           | 67           | 100           |

## Evaluation



To evaluate VISTA on Cora with the default 5-shot setting, run:

```
python main.py
```



### Evaluation arguments



| Argument                           | Description                                                  | Default             |
| ---------------------------------- | ------------------------------------------------------------ | ------------------- |
| `-d`, `--data`, `--dataset`        | Dataset to evaluate. Use `all` to evaluate every supported dataset. | `cora`              |
| `-k`, `--k`, `--shot`, `--shots`   | Number of labelled training nodes per class.                 | `5`                 |
| `--val`                            | Number of labelled validation nodes per class. Remaining labelled nodes are used for testing. | `10`                |
| `-r`, `--run`, `--runs`, `--seeds` | Number of independent random splits.                         | `5`                 |
| `--seed_start`                     | First random seed. Runs use seeds from `seed_start` to `seed_start + runs - 1`. | `0`                 |
| `--device`                         | Computation device, such as `auto`, `cpu`, `cuda:0`, or `cuda:1`. | `auto`              |
| `--split_policy`                   | Split policy: `auto`, `require`, or `regenerate`.            | `auto`              |
| `--data_dir`                       | Root directory containing `<dataset>/processed/data.pt`.     | `vista/data`        |
| `--split_dir`                      | Directory used to save and load train/validation/test splits. | `<data_dir>/splits` |
| `--output`                         | Directory used to save evaluation results.                   | `results`           |
| `--tag`                            | Optional suffix added to result filenames.                   | empty               |

## Reproducibility notes

- **Hardware.** The accuracy results in the paper were obtained on an NVIDIA GeForce RTX 3090. On other devices, including CPUs, random number streams differ and the five-seed mean accuracy may shift by several points.
- **Amazon.** Of the 22,299 labelled nodes, 3,124 belong to hyperedges and 19,175 are isolated. Including both groups leaves 22,224 test nodes for 5-shot and 22,234 for 3-shot evaluation.
- **NTU2012.** The smallest class has only 10 nodes. Use `--val 3` for both shot settings so that training and test nodes remain. The other datasets use `--val 10`.
- **Mean rank (Table 2).** VISTA ranks first on eight datasets and second on ModelNet40. Only its rank on Amazon changes with the precision used for ranking.
  - **1.50 (reported rank).** Using two decimal places, AllSetTransformer ranks fourth on Amazon at 21.32% and VISTA fifth at 21.25%. VISTA's mean rank is `(8 × 1 + 2 + 5) / 10 = 1.50`.
  - **1.45 (recalculated from the displayed scores).** Table 2 rounds both scores to 21.3%. Treating them as tied assigns each method the average of fourth and fifth place, `(4 + 5) / 2 = 4.5`. VISTA's mean rank then becomes `(8 × 1 + 2 + 4.5) / 10 = 1.45`.
- **Cora (Tables 2 and 3).** The five-seed population standard deviation is 11.14946. Rounding twice (11.15, then 11.2) explains Table 2. Direct rounding gives **60.2 ± 11.1**.
- **Figure 4.** We retrained VISTA on the same five splits as Table 3. On CiteSeer, three splits yielded different best epochs and the mean changed from 50.56% to 50.74%. Both sweeps share the default runs. Figure 4 averages five datasets, while Tables C4 and C5 average eight.
- **Robustness (Tables 4 and C3).** Rounding after subtraction can explain a 0.01-point discrepancy. Test labels guide offline adversarial rewiring. The frozen models receive only the perturbed graph and features.
- **Diagnostics.** In Table A1, removing a membership reduced local loss in 42.43% of cases on average. Table C2 measures how well risk identifies harmful memberships. For observed memberships, Holm correction covers 28 tests across seven datasets, two attenuation settings and two comparisons.
