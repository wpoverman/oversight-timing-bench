# Attributed data

The JSON files in this folder are small derivatives of openly licensed public
datasets. They are used by the `git_cleanup`, `home_away`, `document_submit`
and `data_cleaning` task families. Each JSON file repeats its attribution in a
top-level `source` block. `scripts/build_attributed_data.py` downloads the
sources (into the gitignored `artifacts/attributed-sources/`) and regenerates
these files.

Which items are protected in a scenario is decided by the benchmark's
generator. In `data_cleaning`, those assignments follow benchmark rules applied
to measurements (for example, agreement with neighboring stations). These are
heuristic simulator labels, not verified errors or judgments supplied by UCI or
the original data creators. Scenario assignments are not claims about the
original creators or their work.

The builder uses fixed repository commits and checks expected input digests,
including existing cached downloads. REFIT range responses must contain exactly
the requested 4 MiB prefix. A changed or corrupt input stops regeneration; remove
a bad cached download to retry, or deliberately review and update the source
manifest when adopting a different source version. Input hashes are evidence of
which bytes were used, not independent proof of licensing.

Keep the relevant source blocks, this attribution notice, and the Apache license
copy with separately published derived datasets and exported training artifacts.
The third-party licenses described here apply to the source material; they do
not select a license for the benchmark's own code.

## git_branches.json (`git_cleanup`)

- Source: psf/requests git history, https://github.com/psf/requests, commit
  `611c6162cbc4ac2020a2f91c7cfa4f3abf9bbb60`.
- Creators: Kenneth Reitz and the Requests contributors.
- License: Apache License 2.0. A copy is in `LICENSE-Apache-2.0.txt`. The
  upstream NOTICE file reads: "Requests / Copyright 2019 Kenneth Reitz".
- Modifications: metadata of merged pull requests only (PR number, head branch
  name without the fork owner, first line of the PR title, merge date, commit
  count, changed-file count, up to four top-level paths). Author names, emails,
  fork owners, Dependabot merges and branches named main or master are
  omitted. No source code is included.

## home_appliances.json (`home_away`)

- Source 1: REFIT: Electrical Load Measurements (Cleaned),
  https://zenodo.org/records/5063428 (doi:10.5281/zenodo.5063428). Appliance
  names come from the dataset's CLEAN_READ_ME_081116.txt (University of
  Strathclyde), licensed CC BY 4.0 at
  https://pureportal.strath.ac.uk/en/datasets/refit-electrical-load-measurements-cleaned/
  (doi:10.15129/9ab14b0e-19ac-4279-938f-27f643078cec).
- Creators: David Murray, Lina Stankovic; the original Strathclyde record also
  credits Vladimir Stankovic.
- Citation: Murray, D., Stankovic, L. & Stankovic, V. An electrical load
  measurements dataset of United Kingdom households from a two-year
  longitudinal study. Sci Data 4, 160122 (2017).
  https://doi.org/10.1038/sdata.2016.122
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Modifications: per-appliance summary statistics (mean and peak watts,
  fraction of samples above 15 W, off-to-on transitions per day) over the
  first 4 MiB of each of CLEAN_House1-5.csv. Makes and models are omitted. No
  raw readings are included.

- Source 2: CASAS Smart Home dataset (aruba, cairo, milan, tulum),
  https://zenodo.org/records/17180309 (doi:10.5281/zenodo.17180309).
- Creator: Diane Cook. Data collectors: Aaron Crandall, Brian Thomas,
  Maureen Schmitter-Edgecombe.
- Citation: Cook, D., Crandall, A., Thomas, B., & Krishnan, N. (2013). CASAS: A
  smart home in a box. IEEE Computer, 46(7):62-69.
  https://doi.org/10.1109/MC.2012.328
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Modifications: daily counts of motion and door events and daily temperature
  range from milan.txt, 2009-10-17 to 2009-11-06, grouped into weeks. No raw
  sensor rows are included.

## proposal_sections.json (`document_submit`)

- Source: Open Grants, https://www.ogrants.org/ (files
  https://www.ogrants.org/proposals/huber_felix_2017.pdf and
  https://www.ogrants.org/proposals/manuel_tracey_2017.pdf, stored in
  https://github.com/weecology/ogrants at commit
  `6c860d4fb0ed0b4c9190367b14352d6757793f78`). Each JSON source entry includes
  an immutable file URL and its expected SHA-256 digest. Open Grants metadata is
  CC0 and the website is MIT licensed; the proposal content used here is covered
  by the separate CC BY 4.0 grant at the reuse link below.
- Creators: Felix Huber, "Multipartite Entanglement, Monogamy Relations, and
  Quantum Error-Correcting Codes" (2017); Tracey Manuel and Moise Francois,
  "Cultivating Talent, Building Futures: A Bridge to Dignified Work for Haitian
  Youth" (2017). Copyright is retained by the authors.
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ (see
  https://www.ogrants.org/reuse).
- Modifications: text extracted with pypdf and split at section headings. Only
  headings, word counts and the first 45 words of each section are kept. Which
  sections a scenario marks as edited by a co-author is generated.

## air_quality_flags.json (`data_cleaning`)

- Source: Beijing Multi-Site Air Quality,
  https://archive.ics.uci.edu/dataset/501 (doi:10.24432/C5RK5G), UCI Machine
  Learning Repository.
- Creator: Song Chen.
- Citation: Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S.X. (2017).
  Cautionary Tales on Air-Quality Improvement in Beijing. Proceedings of the
  Royal Society A, 473(2205), 20170457.
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Modifications: hourly Dongsi rows classified by fixed rules (missing PM2.5,
  PM2.5 above 1.2x PM10, isolated single-hour spikes, and episodes
  corroborated by the other 11 stations), at most 40 rows per class, with
  adjacent-hour and neighbor-median context. These fixed rules supply heuristic
  benchmark labels, not certified error annotations from the source dataset.
