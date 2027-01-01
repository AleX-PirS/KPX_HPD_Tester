> Исторический документ. Пути запуска и команды относятся к исходному релизу, а не к V10.3. Актуальный запуск: `start_kpx.bat` из корня проекта.

# Autonomous validation v7.4c

- 5 new tests passed, including original archive selection manifest and union grid, synthetic Gaussian center/width and saturated-sample exclusion, socketpair replay of all paired clock profiles and DL/exposure plus injection, restriction of ordinary apply to existing profiles. Test grids shortened in replay; no live I/O.
- 6 pre-existing v7.2c physical transport regression tests passed in the same run (11 total). See validation/v74c/physical_tests.txt.
- 16 pilot and benchmark tests passed. One existing GUI test could not run because PyQt6 is not installed; see validation/v74c/benchmark_tests.txt. The modified GUI was syntax-compiled but no actual Qt runtime test was possible.
- FCLK 50 bank re-extracted from exact stock MGPDLab v2.05 executable with expected SHA256 and byte-for-byte match to the prior evidence. See validation/v74c/fclk_banks_reextracted.json.
- Actual reference selection based on uploaded hardware data (two recent spatial pilot archives and historical FAST analysis). No new physical shots, no actual qualification of high-speed SCLK 10/20 or FCLK50, no validation of constant-FCLK mode on hardware, no server firmware changes. No claim of scientific equivalence from replay.
- Ordinary science source tree remains byte-identical to v7.3c, except driver integrity manifest updated for two driver files containing the additional extracted FCLK bank and associated validation message. Prior comparison resume allowed for v7.3c under existing common hash and stock checks.
