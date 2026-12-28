# Estimating Joint Queries from Unlinked Block Histograms

**Zhonghan Wang, Independent Researcher**

Preprint and verification artifact, version 1.3.1.

Unlinked block histograms preserve block counts while hiding which values occurred in the same record. The paper studies the batch complexity of joint queries, the minimax risk of diffuse mixed-order designs, and limiting experiments on a fixed parity fiber.

- [Preprint PDF](paper/main.pdf)
- [LaTeX source](paper/src/)
- [Verification artifact](verification/README.md)
- [BibTeX citation](CITATION.bib)

## Reproduce the finite checks

Python 3.10+ with the standard library suffices.

~~~sh
cd verification
shasum -a 256 -c SHA256SUMS && python3 -I -S reproduce_verification.py
~~~

The last line is **PASS v1.3.1**. Appendix I describes the scope of the finite checks.

## Build the preprint

Run the following command in a fresh copy of the source directory with Tectonic 0.17.0 and an initialized TeX bundle:

~~~sh
cd paper/src
tectonic --only-cached --keep-logs main.tex
~~~

See [LICENSE](LICENSE) for rights and third-party notices.

## Archive and provenance

The signed preprint is archived at [Zenodo](https://doi.org/10.5281/zenodo.25441120). The PDF in this repository is identical to that version. The paper is a preprint. The verification program checks the finite calculations in Appendix I.

Zhonghan Wang directed the research and set the verification criteria. AI tools assisted in preparing and checking the research materials. OpenAI Codex repackaged and verified this release. The rights notice in LICENSE applies.
