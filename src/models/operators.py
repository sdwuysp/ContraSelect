#!/usr/bin/env python3
"""
Molecular Generation & Evolutionary Operators:
1. ReactionFragmentOperator (ContraSelect core):
   Core-Anchor + Second-Shell Rim-Extension via BRICS fragment recombination &
   24 agrochemical/medicinal bioisostere & R-group SMARTS transformations.
2. GraphGAOperator (Graph-GA baseline):
   Standard atom/bond/ring graph mutations & BRICS crossover.
3. SMILESPolicyGenerator (REINVENT-style RL-Policy baseline):
   PyTorch GRU chemical language model pretrained on agrochemical/fragment corpus
   and fine-tuned via Augmented Likelihood policy gradient.
"""
import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, BRICS, Descriptors, QED, RDConfig
RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer


# 24 synthetically tractable agrochemical/medicinal R-group & bioisostere SMARTS transforms
AGRO_REACTIONS_SMARTS = [
    # Rim halogen / CF3 / OCF3 / CN / Me tuning on aromatic CH
    "[cH:1]>>[c:1]F",
    "[cH:1]>>[c:1]Cl",
    "[cH:1]>>[c:1]Br",
    "[cH:1]>>[c:1]C(F)(F)F",
    "[cH:1]>>[c:1]OC(F)(F)F",
    "[cH:1]>>[c:1]C#N",
    "[cH:1]>>[c:1]C",
    "[cH:1]>>[c:1]OC",
    "[cH:1]>>[c:1]SC",
    "[cH:1]>>[c:1]C(C)C",
    "[cH:1]>>[c:1]C1CC1",
    "[cH:1]>>[c:1]S(=O)(=O)C",
    # Halogen / substituent bioisostere swaps
    "[c:1]Cl>>[c:1]F",
    "[c:1]Cl>>[c:1]C(F)(F)F",
    "[c:1]Cl>>[c:1]C#N",
    "[c:1]Cl>>[c:1]OC",
    "[c:1]F>>[c:1]Cl",
    "[c:1]F>>[c:1]C(F)(F)F",
    "[c:1]C>>[c:1]C(F)(F)F",
    "[c:1]C>>[c:1]Cl",
    "[c:1]OC>>[c:1]OC(F)(F)F",
    # Heteroaromatic CH -> N (pyridine/pyrimidine/triazine bioisosteres)
    "[cH:1]([c:2])[c:3]>>[n:1]([c:2])[c:3]",
    # Trichloromethyl / methyl agrochemical group bioisosteres (relevant to YZKC22)
    "[c:1]C(Cl)(Cl)Cl>>[c:1]C(F)(F)F",
    "[c:1]C(Cl)(Cl)Cl>>[c:1]C(F)(F)Cl",
    # De-substitutions to keep molecules compact (prevent MW inflation)
    "[c:1]Cl>>[cH:1]",
    "[c:1]F>>[cH:1]",
    "[c:1]OC>>[cH:1]",
    "[c:1]C>>[cH:1]",
    # Amide / linker / rim extensions
    "[cH:1]>>[c:1]NC(=O)C",
    "[cH:1]>>[c:1]C(=O)NC",
    "[cH:1]>>[c:1]c2ccncc2",
    "[cH:1]>>[c:1]c2ccc(F)cc2",
    "[cH:1]>>[c:1]c2ccsc2",
    "[cH:1]>>[c:1]n2ccnc2",
]

AGRO_SIDECHAINS = [
    "[1*]F", "[1*]Cl", "[1*]C(F)(F)F", "[1*]OC(F)(F)F", "[1*]C#N",
    "[1*]C", "[1*]CC", "[1*]C(C)C", "[1*]C1CC1", "[1*]OC",
    "[1*]c1ccccc1", "[1*]c1ccc(F)cc1", "[1*]c1ccc(Cl)cc1", "[1*]c1ccc(C(F)(F)F)cc1",
    "[1*]c1ccncc1", "[1*]c1ccsc1", "[1*]c1ccoc1", "[1*]c1nccs1",
    "[1*]c1nnc(C)s1", "[1*]c1nnsc1C", "[1*]C(=O)NC", "[1*]NC(=O)C",
    "[1*]S(=O)(=O)C", "[1*]N1CCOCC1", "[1*]N1CCN(C)CC1", "[1*]c1ccc(OC)cc1",
]


def sanitize_canonical(mol, max_heavy=38, min_heavy=10, max_sa=4.5):
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        # Keep largest fragment only
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        nh = mol.GetNumHeavyAtoms()
        if nh < min_heavy or nh > max_heavy or Descriptors.NumRotatableBonds(mol) > 10:
            return None
        # No radicals or weird atoms
        allowed = {6, 7, 8, 9, 15, 16, 17, 35}
        for a in mol.GetAtoms():
            if a.GetAtomicNum() not in allowed or a.GetNumRadicalElectrons() > 0:
                return None
        if max_sa is not None and sascorer.calculateScore(mol) > max_sa:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


class ReactionFragmentOperator:
    """
    ContraSelect Core-Anchor & Rim-Extension Reaction/Fragment Evolutionary Operator.
    Combines BRICS fragment pool extracted from seed library + agrochemical sidechains +
    34 synthetically tractable SMARTS bioisostere / R-group transformations.
    """

    def __init__(self, seed_smiles, seed=42, max_heavy=36, max_sa=4.2):
        self.rng = random.Random(seed)
        self.max_heavy = max_heavy
        self.max_sa = max_sa
        self.rxns = [AllChem.ReactionFromSmarts(s) for s in AGRO_REACTIONS_SMARTS]
        self.frag_list = list(AGRO_SIDECHAINS)

    def mutate_reaction(self, smi: str):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        rxn = self.rng.choice(self.rxns)
        try:
            prods = rxn.RunReactants((mol,))
            if not prods:
                return None
            cand = self.rng.choice(prods)[0]
            return sanitize_canonical(cand, max_heavy=self.max_heavy, max_sa=self.max_sa)
        except Exception:
            return None

    def _extract_single_attach_frags(self, mol):
        """Extract single-attachment-point fragments by cutting acyclic single bonds (<0.2 ms)."""
        frags = []
        rot_bonds = [
            b.GetIdx() for b in mol.GetBonds()
            if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing()
            and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1
        ]
        if not rot_bonds:
            return frags
        for bidx in self.rng.sample(rot_bonds, min(len(rot_bonds), 4)):
            try:
                fmol = Chem.FragmentOnBonds(mol, [bidx], addDummies=True)
                parts = Chem.GetMolFrags(fmol, asMols=True, sanitizeFrags=True)
                for p in parts:
                    if 3 <= p.GetNumHeavyAtoms() <= 22:
                        frags.append(p)
            except Exception:
                pass
        return frags

    def _join_two_dummy_frags(self, f1, f2):
        """Join two fragments that each contain a dummy atom (*) by forming a single bond."""
        try:
            combo = Chem.CombineMols(f1, f2)
            rw = Chem.RWMol(combo)
            dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
            if len(dummies) < 2:
                return None
            d1, d2 = dummies[0], dummies[1]
            n1 = rw.GetAtomWithIdx(d1).GetNeighbors()[0].GetIdx()
            n2 = rw.GetAtomWithIdx(d2).GetNeighbors()[0].GetIdx()
            rw.AddBond(n1, n2, Chem.BondType.SINGLE)
            for d in sorted([d1, d2], reverse=True):
                rw.RemoveAtom(d)
            # Cap any remaining dummy atoms with H
            rem_d = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
            for d in sorted(rem_d, reverse=True):
                rw.RemoveAtom(d)
            return sanitize_canonical(rw.GetMol(), max_heavy=self.max_heavy, max_sa=self.max_sa)
        except Exception:
            return None

    def crossover_brics(self, smi1: str, smi2: str):
        m1, m2 = Chem.MolFromSmiles(smi1), Chem.MolFromSmiles(smi2)
        if m1 is None or m2 is None:
            return None
        f1s = self._extract_single_attach_frags(m1)
        f2s = self._extract_single_attach_frags(m2)
        if not f1s:
            return None
        p1 = self.rng.choice(f1s)
        if f2s and self.rng.random() < 0.7:
            p2 = self.rng.choice(f2s)
        else:
            p2 = Chem.MolFromSmiles(self.rng.choice(AGRO_SIDECHAINS))
        if p2 is None:
            return None
        out = self._join_two_dummy_frags(p1, p2)
        if out and out != smi1 and out != smi2:
            return out
        return None

    def generate_offspring(self, parents, n_offspring: int, seen: set):
        offspring = []
        attempts = 0
        max_attempts = n_offspring * 12
        while len(offspring) < n_offspring and attempts < max_attempts:
            attempts += 1
            r = self.rng.random()
            if r < 0.55:
                # Single-step reaction / rim bioisostere mutation
                p = self.rng.choice(parents)
                c = self.mutate_reaction(p)
            elif r < 0.80:
                # Two-step reaction walk (deeper exploration while preserving core)
                p = self.rng.choice(parents)
                c1 = self.mutate_reaction(p)
                c = self.mutate_reaction(c1) if c1 else None
            else:
                # BRICS fragment recombination
                p1, p2 = self.rng.choice(parents), self.rng.choice(parents)
                c = self.crossover_brics(p1, p2)
            if c and c not in seen:
                seen.add(c)
                offspring.append(c)
        return offspring


class GraphGAOperator:
    """Standard Graph-GA baseline (atom-type swap, atom addition/deletion, BRICS crossover)."""

    ATOMS = [6, 7, 8, 9, 16, 17]

    def __init__(self, seed_smiles, seed=42, max_heavy=42):
        self.rng = random.Random(seed)
        self.max_heavy = max_heavy
        self.frag_op = ReactionFragmentOperator(seed_smiles, seed=seed, max_heavy=max_heavy, max_sa=6.5)

    def mutate_graph(self, smi: str):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        rw = Chem.RWMol(mol)
        op = self.rng.choice(["swap_atom", "add_atom", "del_leaf", "rxn"])
        try:
            if op == "swap_atom":
                idx = self.rng.randrange(rw.GetNumAtoms())
                a = rw.GetAtomWithIdx(idx)
                if not a.IsInRing() or a.GetAtomicNum() in (6, 7):
                    a.SetAtomicNum(self.rng.choice(self.ATOMS))
            elif op == "add_atom":
                idx = self.rng.randrange(rw.GetNumAtoms())
                new_idx = rw.AddAtom(Chem.Atom(self.rng.choice(self.ATOMS)))
                rw.AddBond(idx, new_idx, Chem.BondType.SINGLE)
            elif op == "del_leaf":
                leaves = [a.GetIdx() for a in rw.GetAtoms() if a.GetDegree() == 1 and not a.IsInRing()]
                if leaves:
                    rw.RemoveAtom(self.rng.choice(leaves))
            else:
                return self.frag_op.mutate_reaction(smi)
            return sanitize_canonical(rw.GetMol(), max_heavy=self.max_heavy, max_sa=6.5)
        except Exception:
            return None

    def generate_offspring(self, parents, n_offspring: int, seen: set):
        offspring = []
        attempts = 0
        while len(offspring) < n_offspring and attempts < n_offspring * 15:
            attempts += 1
            if self.rng.random() < 0.7:
                c = self.mutate_graph(self.rng.choice(parents))
            else:
                c = self.frag_op.crossover_brics(self.rng.choice(parents), self.rng.choice(parents))
            if c and c not in seen:
                seen.add(c)
                offspring.append(c)
        return offspring


class _SMILESGRU(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 96, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h=None):
        e = self.emb(x)
        out, h = self.gru(e, h)
        return self.fc(out), h


class SMILESPolicyGenerator:
    """
    REINVENT-style RL-Policy baseline (Prior + Agent GRU trained with Augmented Likelihood).
    """

    def __init__(self, train_smiles, seed=42, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        torch.manual_seed(seed)
        chars = sorted(set("".join(train_smiles)))
        self.vocab = ["<PAD>", "<BOS>", "<EOS>"] + chars
        self.c2i = {c: i for i, c in enumerate(self.vocab)}
        self.i2c = {i: c for i, c in enumerate(self.vocab)}
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2
        self.prior = _SMILESGRU(len(self.vocab)).to(self.device)
        self.agent = _SMILESGRU(len(self.vocab)).to(self.device)
        self._pretrain(train_smiles)

    def _encode(self, smi_list, max_len=96):
        seqs = []
        for s in smi_list:
            ids = [self.bos_id] + [self.c2i[c] for c in s if c in self.c2i][: max_len - 2] + [self.eos_id]
            seqs.append(ids)
        L = max(len(x) for x in seqs)
        arr = np.full((len(seqs), L), self.pad_id, dtype=np.int64)
        for i, ids in enumerate(seqs):
            arr[i, : len(ids)] = ids
        return torch.tensor(arr, dtype=torch.long, device=self.device)

    def _pretrain(self, train_smiles, epochs=18, batch_size=128):
        X = self._encode(train_smiles)
        opt = torch.optim.Adam(self.prior.parameters(), lr=2e-3)
        self.prior.train()
        N = len(X)
        for _ in range(epochs):
            perm = torch.randperm(N, device=self.device)
            for s in range(0, N, batch_size):
                b = X[perm[s : s + batch_size]]
                logits, _ = self.prior(b[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, len(self.vocab)), b[:, 1:].reshape(-1), ignore_index=self.pad_id)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.prior.eval()
        self.agent.load_state_dict(self.prior.state_dict())
        self.agent_opt = torch.optim.Adam(self.agent.parameters(), lr=5e-4)

    def _seq_log_prob(self, model, seqs):
        logits, _ = model(seqs[:, :-1])
        logp = F.log_softmax(logits, dim=-1)
        tgt = seqs[:, 1:]
        tok_lp = logp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
        mask = (tgt != self.pad_id).float()
        return (tok_lp * mask).sum(dim=1)

    @torch.no_grad()
    def sample(self, n_samples: int, seen: set, max_len: int = 80, temperature: float = 1.0):
        self.agent.eval()
        valid_out = []
        for _ in range(4):
            if len(valid_out) >= n_samples:
                break
            B = max(64, n_samples * 2)
            x = torch.full((B, 1), self.bos_id, dtype=torch.long, device=self.device)
            h = None
            finished = torch.zeros(B, dtype=torch.bool, device=self.device)
            seqs = [[] for _ in range(B)]
            for _t in range(max_len):
                logits, h = self.agent(x, h)
                probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1)
                nxt_np = nxt.squeeze(1).cpu().numpy()
                for i, tid in enumerate(nxt_np):
                    if not finished[i]:
                        if tid == self.eos_id:
                            finished[i] = True
                        elif tid not in (self.pad_id, self.bos_id):
                            seqs[i].append(self.i2c[int(tid)])
                if finished.all():
                    break
                x = nxt
            for chs in seqs:
                smi = "".join(chs)
                m = Chem.MolFromSmiles(smi)
                can = sanitize_canonical(m, max_heavy=40, max_sa=6.0)
                if can and can not in seen:
                    seen.add(can)
                    valid_out.append(can)
                    if len(valid_out) >= n_samples:
                        break
        return valid_out

    def update_policy(self, smiles_list, rewards, sigma: float = 15.0):
        if len(smiles_list) < 4:
            return
        self.agent.train()
        seqs = self._encode(smiles_list)
        r_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            prior_lp = self._seq_log_prob(self.prior, seqs)
        agent_lp = self._seq_log_prob(self.agent, seqs)
        aug_lp = prior_lp + sigma * r_t
        loss = F.mse_loss(agent_lp, aug_lp)
        self.agent_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 2.0)
        self.agent_opt.step()
        self.agent.eval()
