# Verification supplement

This artifact reproduces the finite calculations and certificates described in Appendix I of *Estimating Joint Queries from Unlinked Block Histograms*, version 1.3.1. It uses only the Python 3.10+ standard library. The script runs offline and needs no datasets or neighboring files.

From this directory on macOS or Linux, run:

~~~sh
shasum -a 256 -c SHA256SUMS && python3 -I -S reproduce_verification.py
~~~

Success is exit code 0 with the last line:

~~~text
PASS v1.3.1
~~~

Expected script SHA-256: 263536a2c886faddc54203d2b52e61e2932882c82a7973d117b6cdc7ac9ec308. Expected complete stdout SHA-256 with LF line endings: 267dd88577804710a538b0c8911cb2a9c00b4e04576d95689024ce0c9bfbc74b.

To check the full output in one run:

~~~sh
shasum -a 256 -c SHA256SUMS && python3 -I -S reproduce_verification.py > verification.stdout && printf '%s\n' '267dd88577804710a538b0c8911cb2a9c00b4e04576d95689024ce0c9bfbc74b  verification.stdout' | shasum -a 256 -c -
~~~

Python assertions must be enabled. The program checks finite identities and rational bounds. The manuscript supplies the proofs of its asymptotic results.
