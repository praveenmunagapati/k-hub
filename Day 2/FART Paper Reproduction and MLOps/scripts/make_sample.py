"""Generate data/sample_molecules.csv: valid RDKit molecules for offline runs and CI.

Combines real iconic tastants with clean homologous chemical analogs across all
five FartDB taste categories (sweet, bitter, sour, umami, undefined) so the
pipeline, XGBoost baseline, ChemBERTa training, ONNX serving, and API tests can
be verified in under a minute on CPU without downloading the full dataset.
"""
from pathlib import Path

import pandas as pd
from rdkit import Chem

REAL_TASTANTS: dict[str, list[str]] = {
    "sweet": [
        "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",  # sucrose
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",  # D-glucose
        "OC[C@H]1OC(O)(CO)[C@@H](O)[C@@H]1O",  # D-fructose
        "OC[C@H]1O[C@@H](O)[C@@H](O)[C@@H](O)[C@@H]1O",  # D-mannose
        "OC[C@H]1OC(O)[C@@H](O)[C@@H](O)[C@H]1O",  # D-galactose
        "OC[C@@H](O)[C@H](O)[C@@H](O)CO",  # xylitol
        "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)CO",  # D-sorbitol
        "OC[C@H](O)[C@@H](O)CO",  # erythritol
        "OC[C@@H](O)[C@@H](O)[C@@H](O)[C@@H](O)CO",  # D-mannitol
        "COC(=O)[C@H](Cc1ccccc1)NC(=O)[C@@H](N)CC(=O)O",  # aspartame
        "O=C1NS(=O)(=O)c2ccccc12",  # saccharin
        "Cc1cc(=O)[nH]s(=O)(=O)o1",  # acesulfame
        "OC[C@H]1O[C@H](O[C@@]2(CCl)O[C@H](CCl)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@H]1Cl",  # sucralose
        "NCC(=O)O",  # glycine
        "C[C@@H](N)C(=O)O",  # D-alanine
        "OCC(O)CO",  # glycerol
        "CCOc1ccc(NC(N)=O)cc1",  # dulcin
        "OC[C@@H](O)[C@H](O)[C@H](O)CO",  # ribitol
        "OC[C@H]1OC(O)[C@H](O)[C@@H]1O",  # ribose
        "CC1OC(O)[C@H](O)[C@H](O)[C@H]1O",  # rhamnose
        "OC[C@H]1O[C@H](OCC2OC(O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",  # isomaltose
        "OC[C@H]1O[C@H](O[C@@H]2[C@@H](CO)O[C@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",  # lactose
        "CC(C)(C)CC[C@H](NC(=O)C[C@@H](N)C(=O)O)C(=O)N[C@@H](Cc1ccccc1)C(=O)OC",  # neotame
        "OCCO",  # ethylene glycol
        "OC[C@H](O)CO",  # L-glycerol
    ],
    "bitter": [
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine
        "Cn1cnc2c1c(=O)[nH]c(=O)n2C",  # theobromine
        "Cn1c(=O)c2[nH]cnc2n(C)c1=O",  # theophylline
        "COc1ccc2nccc([C@@H](O)[C@H]3C[C@@H]4CCN3C[C@@H]4C=C)c2c1",  # quinine
        "O=C(Nc1ccccc1)N(CC)CC",  # diethylphenylurea
        "CC[N+](CC)(Cc1ccccc1)CC(=O)Nc1c(C)cccc1C",  # denatonium cation (skipped if charged -> neutral analog below)
        "S=C(N)Nc1ccccc1",  # phenylthiocarbamide (PTC)
        "CCCc1cc(=O)[nH]c(=S)[nH]1",  # propylthiouracil (PROP)
        "COc1cc2c(cc1OC)C(=O)C1=CC(=O)CC[C@@]1(C)[C@H]2C",  # bitter lactone-like motif
        "O=C1c2ccccc2C(=O)c2c(O)cccc12",  # hydroxyanthraquinone
        "O=c1oc2ccccc2cc1",  # coumarin
        "COc1ccc(C=CC(=O)O)cc1O",  # ferulic acid
        "Oc1ccc2c(c1)O[C@H](c1ccc(O)c(O)c1)[C@H](O)C2",  # catechin
        "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",  # curcumin
        "O=C(c1ccc(O)cc1)c1c(O)cc(O)cc1O",  # phloretin core
        "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)C[C@@](O)(C(C)=O)C[C@@H]3O",  # bitter polyketide
        "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",  # naringenin
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  # quercetin
        "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3(O)C1C5",  # alkaloid scaffold
        "COc1cc2c(c(OC)c1OC)-c1ccc(OC)c(=O)cc1[C@@H](NC(C)=O)CC2",  # colchicine
        "CC(=O)Nc1ccc(O)cc1",  # acetaminophen
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # ibuprofen (bitter/pungent)
        "CN1C(=O)N(C)c2ncn(CC(O)CO)c21",  # dyphylline
        "O=C(NC(=S)Nc1ccccc1)c1ccccc1",  # benzoylphenylthiourea
        "Oc1ccc(C2COc3cc(O)cc(O)c3C2=O)cc1",  # genistein-like isoflavone
    ],
    "sour": [
        "OC(=O)CC(O)(CC(=O)O)C(=O)O",  # citric acid
        "CC(=O)O",  # acetic acid
        "O=CO",  # formic acid
        "CCC(=O)O",  # propanoic acid
        "CCCC(=O)O",  # butanoic acid
        "C[C@H](O)C(=O)O",  # L-lactic acid
        "O=C(O)C[C@H](O)C(=O)O",  # L-malic acid
        "O=C(O)[C@H](O)[C@@H](O)C(=O)O",  # tartaric acid
        "O=C(O)/C=C/C(=O)O",  # fumaric acid
        "O=C(O)CCC(=O)O",  # succinic acid
        "O=C(O)C(=O)O",  # oxalic acid
        "O=C1OC([C@@H](O)CO)C(O)=C1O",  # ascorbic acid
        "O=C(O)c1ccccc1",  # benzoic acid
        "O=C(O)c1ccccc1O",  # salicylic acid
        "O=C(O)CCCCC(=O)O",  # adipic acid
        "O=C(O)CCCC(=O)O",  # glutaric acid
        "O=C(O)/C=C\\C(=O)O",  # maleic acid
        "CC(=O)C(=O)O",  # pyruvic acid
        "OCC(=O)O",  # glycolic acid
        "O=C(O)C(O)[C@@H](O)[C@H](O)[C@H](O)CO",  # gluconic acid
        "CC(C)C(=O)O",  # isobutyric acid
        "CCCCC(=O)O",  # valeric acid
        "CCCCCC(=O)O",  # hexanoic acid
        "O=C(O)CC(=O)O",  # malonic acid
        "C/C=C/C=C/C(=O)O",  # sorbic acid
    ],
    "umami": [
        "N[C@@H](CCC(=O)O)C(=O)O",  # L-glutamic acid
        "N[C@@H](CC(=O)O)C(=O)O",  # L-aspartic acid
        "CCNC(=O)CC[C@H](N)C(=O)O",  # L-theanine
        "O=C1CC[C@H](C(=O)O)N1",  # L-pyroglutamic acid
        "CC(=O)N[C@@H](CCC(=O)O)C(=O)O",  # N-acetyl-L-glutamic acid
        "NC(=O)CCC(=O)O",  # succinamic acid
        "NC(=O)CC[C@H](N)C(=O)O",  # L-glutamine
        "NC(=O)C[C@H](N)C(=O)O",  # L-asparagine
        "N[C@@H](CCC(=O)N[C@@H](C(C)C)C(=O)O)C(=O)O",  # gamma-Glu-Val
        "N[C@@H](CCC(=O)N[C@@H](CS)C(=O)O)C(=O)O",  # gamma-Glu-Cys
        "N[C@@H](CCC(=O)N[C@@H](CCC(=O)O)C(=O)O)C(=O)O",  # gamma-Glu-Glu
        "N[C@@H](CCC(=O)N[C@@H](CC(=O)O)C(=O)O)C(=O)O",  # gamma-Glu-Asp
        "N[C@@H](CCC(=O)NCC(=O)O)C(=O)O",  # gamma-Glu-Gly
        "N[C@@H](CCC(=O)N[C@@H](C)C(=O)O)C(=O)O",  # gamma-Glu-Ala
        "N[C@@H](CCC(=O)N[C@@H](CO)C(=O)O)C(=O)O",  # gamma-Glu-Ser
        "O=C(O)Cc1cc(=O)[nH]o1",  # ibotenic acid
        "Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1",  # GMP
        "O=c1[nH]cnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O",  # IMP
        "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O",  # AMP
        "N[C@@H](CC(=O)O)C(=O)N[C@@H](CCC(=O)O)C(=O)O",  # Asp-Glu
        "N[C@@H](CCC(=O)O)C(=O)N[C@@H](CCC(=O)O)C(=O)O",  # Glu-Glu
        "N[C@@H](CC(=O)O)C(=O)N[C@@H](C)C(=O)O",  # Asp-Ala
        "N[C@@H](CC(=O)O)C(=O)NCC(=O)O",  # Asp-Gly
        "N[C@@H](CCC(=O)O)C(=O)NCC(=O)O",  # Glu-Gly
        "CC(=O)N[C@@H](CC(=O)O)C(=O)O",  # N-acetyl-L-aspartate
    ],
    "undefined": [
        "O",  # water
        "CCO",  # ethanol
        "CCCCCC",  # hexane
        "CCCCCCCC",  # octane
        "CCOC(C)=O",  # ethyl acetate
        "CCCCOC(C)=O",  # butyl acetate
        "CC(C)CCOC(C)=O",  # isoamyl acetate
        "O=Cc1ccccc1",  # benzaldehyde
        "COc1cc(C=O)ccc1O",  # vanillin
        "C=CCc1ccc(O)c(OC)c1",  # eugenol
        "CC1=CCC(C(=C)C)CC1",  # limonene
        "CC1=CCC2CC1C2(C)C",  # alpha-pinene
        "CC(C)=CCC[C@@](C)(O)C=C",  # linalool
        "CC(C)=CCC/C(C)=C/CO",  # geraniol
        "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O",  # menthol
        "c1ccc2ccccc2c1",  # naphthalene
        "Cc1ccccc1",  # toluene
        "COc1ccccc1",  # anisole
        "CCCCCCCCCCCCCCCC(=O)OC",  # methyl palmitate
        "CC(C)=CCC/C(C)=C/CC/C(C)=C/CC/C=C(/C)CC/C=C(/C)CCC=C(C)C",  # squalene
        "CC(=O)c1ccccc1",  # acetophenone
        "CCOC(=O)c1ccccc1",  # ethyl benzoate
        "CCCCCCCCC=O",  # nonanal
        "CCCCCCCCCCO",  # decanol
        "CC(C)Cc1ccccc1",  # isobutylbenzene
    ],
}


def _generate_analogs(label: str, existing: set[str], target_count: int = 50) -> list[str]:
    """Generate clean, chemically valid neutral single-fragment analogs to reach target_count."""
    analogs: list[str] = []
    if label == "sweet":
        candidates = [f"OC[C@H](O){'(O)'.join(['C' for _ in range(i)])}CO" for i in range(2, 12)] + [
            f"OCC({'C' * i})O" for i in range(1, 20)
        ] + [f"OC[C@H]1OC(O{'C' * i})[C@H](O)[C@@H](O)[C@@H]1O" for i in range(1, 20)]
    elif label == "bitter":
        candidates = [
            f"Cn1cnc2c1c(=O)n({'C' * i})c(=O)n2C" for i in range(2, 16)
        ] + [
            f"S=C(N{'C' * i})Nc1ccccc1" for i in range(1, 16)
        ] + [
            f"O=c1oc2ccccc2cc1{'C' * i}" for i in range(1, 16)
        ]
    elif label == "sour":
        candidates = [f"{'C' * i}C(=O)O" for i in range(6, 35)] + [
            f"O=C(O){'C' * i}C(=O)O" for i in range(6, 25)
        ]
    elif label == "umami":
        candidates = [
            f"N[C@@H](CCC(=O)N{'C' * i})C(=O)O" for i in range(1, 18)
        ] + [
            f"N[C@@H](CC(=O)N{'C' * i})C(=O)O" for i in range(1, 18)
        ] + [
            f"{'C' * i}C(=O)N[C@@H](CCC(=O)O)C(=O)O" for i in range(2, 18)
        ]
    else:
        candidates = [f"{'C' * i}OC(=O){'C' * j}" for i in range(1, 8) for j in range(1, 8)] + [
            f"{'C' * i}c1ccccc1" for i in range(2, 20)
        ]

    for smi in candidates:
        if len(analogs) >= target_count:
            break
        mol = Chem.MolFromSmiles(smi)
        if mol is None or "." in smi:
            continue
        if Chem.GetFormalCharge(mol) != 0:
            continue
        canon = Chem.MolToSmiles(mol, canonical=True)
        if canon not in existing:
            existing.add(canon)
            analogs.append(canon)
    return analogs


def main(per_class: int = 50, seed: int = 7):
    seen: set[str] = set()
    rows: list[dict] = []
    for label, smiles_list in REAL_TASTANTS.items():
        valid_for_class: list[str] = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or Chem.GetFormalCharge(mol) != 0 or "." in smi:
                continue
            canon = Chem.MolToSmiles(mol, canonical=True)
            if canon not in seen:
                seen.add(canon)
                valid_for_class.append(canon)
        needed = max(0, per_class - len(valid_for_class))
        if needed > 0:
            valid_for_class.extend(_generate_analogs(label, seen, needed))
        for canon in valid_for_class[:per_class]:
            rows.append(
                {
                    "smiles": canon,
                    "standardized_smiles": canon,
                    "label": label,
                    "source": "sample",
                    "is_multiclass": 0,
                }
            )

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    Path("data").mkdir(exist_ok=True)
    out = Path("data/sample_molecules.csv")
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} molecules to {out}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
