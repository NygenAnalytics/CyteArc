import ast
import json
import re
import tomllib
from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml


_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_DOCS_SOURCE = _REPOSITORY_ROOT / "docs" / "source"
_MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_DOI_LINK = re.compile(
    r"""(?:https?://(?:dx\.)?doi\.org/|\bdoi:)(10\.\d{4,9}/[^\s)<>\]"']+)""",
    re.IGNORECASE,
)
_AGENT_PAGES = {"analysis_with_agents.md"}


def _project() -> dict:
    return yaml.safe_load((_DOCS_SOURCE / "myst.yml").read_text())["project"]


def _source_text(path: Path) -> str:
    if path.suffix != ".ipynb":
        return path.read_text()
    notebook = json.loads(path.read_text())
    return "\n".join(
        cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        for cell in notebook["cells"]
    )


def _pages() -> list[Path]:
    return sorted(
        path for path in _DOCS_SOURCE.rglob("*") if path.suffix in {".md", ".ipynb"}
    )


def _prose(path: Path) -> str:
    """A page's text outside code: Markdown, or a notebook's Markdown cells."""
    if path.suffix != ".ipynb":
        text = path.read_text()
    else:
        cells = json.loads(path.read_text())["cells"]
        text = "\n".join(
            "".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"
        )
    return re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.DOTALL)


def _anchors(path: Path) -> set[str]:
    """The anchors of a page: its labels, and the words of each heading without one."""
    text = _prose(path)
    labels = set(re.findall(r"^\(([^)\s]+)\)=\s*$", text, re.MULTILINE))
    headings = re.findall(
        r"^(\([^)\s]+\)=\s*\n(?:\s*\n)?)?#+ (.+)$", text, re.MULTILINE
    )
    return labels | {
        re.sub(r"[^\w\s-]", "", heading).strip().lower().replace(" ", "-")
        for labeled, heading in headings
        if not labeled
    }


def _toc_files(entries: list[dict]) -> set[str]:
    files = {entry["file"] for entry in entries if "file" in entry}
    for entry in entries:
        files.update(_toc_files(entry.get("children", [])))
    return files


def test_llms_index_links_to_local_documentation() -> None:
    contents = (_DOCS_SOURCE / "llms.txt").read_text()
    targets = _MARKDOWN_LINK.findall(contents)

    assert targets
    for target in targets:
        assert "://" not in target
        page = target.split("#", maxsplit=1)[0]
        if page.startswith("api/"):
            source = _DOCS_SOURCE / "reference" / page.replace(".html", ".md")
        else:
            stem = _DOCS_SOURCE / (
                "index" if page == "./" else page.rstrip("/").replace("-", "_")
            )
            candidates = [
                path
                for suffix in (".md", ".ipynb")
                if (path := stem.with_suffix(suffix)).is_file()
            ]
            assert len(candidates) == 1, (target, candidates)
            source = candidates[0]
        assert source.resolve().is_relative_to(_DOCS_SOURCE.resolve())
        assert source.is_file(), target


def test_llms_index_lists_each_page_under_its_sidebar_section() -> None:
    # Assistants read llms.txt in place of the sidebar, so each page sits under
    # the same section in both, in the same order. The build exports no route
    # for an excluded page, so the index cannot link one.
    project = _project()
    sidebar: dict[str, str] = {}
    excluded: set[str] = set()
    for entry in project["toc"]:
        for page in entry.get("children", []):
            if "file" not in page:
                continue
            route = re.sub(r"\.(?:md|ipynb)$", "/", page["file"]).replace("_", "-")
            if any(fnmatch(page["file"], rule) for rule in project["exclude"]):
                excluded.add(route)
            else:
                sidebar[route] = entry["title"]
    listed: dict[str, str] = {}
    section = ""
    for line in (_DOCS_SOURCE / "llms.txt").read_text().splitlines():
        if line.startswith("## "):
            section = line.removeprefix("## ")
        elif link := re.match(r"- \[[^\]]+\]\(([^)]+)\)", line):
            listed[link[1]] = section

    assert [(listed[route], route) for route in listed if route in sidebar] == [
        (sidebar[route], route) for route in sidebar if route in listed
    ]
    assert not excluded & set(listed)
    assert set(sidebar) - set(listed) == {
        "reference/license/",
        "reference/third-party-notices/",
    }


def test_markdown_pages_open_with_their_own_title() -> None:
    # The discovery export reads a page from its first h1, and MyST renders an
    # h1 only for a heading in the page itself, not for one an include brings in.
    untitled = []
    for page in sorted(_toc_files(_project()["toc"])):
        if not page.endswith(".md"):
            continue
        body = re.sub(
            r"\A---\n.*?\n---\n", "", (_DOCS_SOURCE / page).read_text(), flags=re.S
        )
        # MyST targets such as "(installation)=" may precede the heading.
        lines = [line for line in body.splitlines() if line.strip()]
        first = next((line for line in lines if not re.fullmatch(r"\(.+\)=", line)), "")
        if not first.startswith("# "):
            untitled.append(page)

    assert untitled == []


def test_navigation_prioritizes_remote_workflows_and_preserves_tutorials() -> None:
    toctree = _project()["toc"]
    sections = {
        entry["title"]: entry["children"] for entry in toctree if "children" in entry
    }

    # Tutorials are grouped by the question that an analysis asks, in the order
    # that an analysis meets those questions, ahead of the reference material.
    assert list(sections) == [
        "Getting started",
        "scRNA-seq preprocessing and structure",
        "Annotation, programs, and visualization",
        "Chromatin and multimodal integration",
        "Integration, mapping, and donor comparisons",
        "Trajectories and fate mapping",
        "Lineage tracing and immune repertoires",
        "Perturbation screens",
        "Data management and interoperability",
        "Public datasets",
        "Reference",
        "Developers",
    ]
    assert {
        "concepts/memory_and_execution.md",
        "reference/remote_storage.md",
    } <= _toc_files(sections["Reference"])
    assert sections["Getting started"][0]["file"] == "quickstart.ipynb"
    assert sections["Getting started"][1]["file"] == ("tutorials/remote_stores.ipynb")
    assert all(
        "children" not in entry for entries in sections.values() for entry in entries
    )

    placements = {
        "Getting started": [
            "quickstart.ipynb",
            "tutorials/remote_stores.ipynb",
            "installation.md",
        ],
        "scRNA-seq preprocessing and structure": [
            "tutorials/scrna_seq.ipynb",
            "tutorials/cell_calling.ipynb",
            "tutorials/ambient_rna.ipynb",
            "tutorials/hto_demultiplexing.ipynb",
            "tutorials/quality_control.ipynb",
            "tutorials/feature_selection.ipynb",
            "tutorials/dimensionality_reduction.ipynb",
            "tutorials/graph_construction.ipynb",
            "tutorials/clustering.ipynb",
            "tutorials/reuse_and_tracing.ipynb",
        ],
        "Annotation, programs, and visualization": [
            "tutorials/annotation.ipynb",
            "tutorials/gene_set_scoring.ipynb",
            "tutorials/cell_cycle.ipynb",
            "tutorials/regulons.ipynb",
            "tutorials/plotting.ipynb",
            "tutorials/imputation.ipynb",
        ],
        "Chromatin and multimodal integration": [
            "tutorials/scatac_seq.ipynb",
            "tutorials/cite_seq.ipynb",
            "tutorials/tea_seq.ipynb",
            "tutorials/multimodal_diagnostics.ipynb",
        ],
        "Integration, mapping, and donor comparisons": [
            "tutorials/composite_datasets.ipynb",
            "tutorials/dataset_merging.ipynb",
            "tutorials/batch_correction.ipynb",
            "tutorials/mapping_and_label_transfer.ipynb",
            "tutorials/condition_comparisons.ipynb",
        ],
        "Trajectories and fate mapping": [
            "tutorials/pseudotime.ipynb",
            "tutorials/fate_mapping.ipynb",
            "tutorials/lineage_dynamics.ipynb",
            "tutorials/lineage_curves.ipynb",
        ],
        "Lineage tracing and immune repertoires": [
            "tutorials/lineage_tracing.ipynb",
            "tutorials/lineage_recorders.ipynb",
            "tutorials/mitochondrial_lineage_tracing.ipynb",
            "tutorials/immune_repertoires.ipynb",
        ],
        "Perturbation screens": ["tutorials/crispr_screens.ipynb"],
        "Data management and interoperability": [
            "tutorials/import_and_export.ipynb",
            "tutorials/seurat_import.ipynb",
            "scanpy.md",
            "seurat.md",
            "scanpy_and_seurat.md",
            "tutorials/data_organization.ipynb",
            "concepts/provenance.md",
            "concepts/cell_order.md",
            "tutorials/custom_analyses.ipynb",
        ],
        "Public datasets": ["tutorials/cytebase_datasets.md"],
    }
    for section, pages in placements.items():
        assert set(pages) <= _toc_files(sections[section]), section
    listed = [
        entry["file"]
        for entries in sections.values()
        for entry in entries
        if "file" in entry
    ]
    assert len(listed) == len(set(listed))

    # Cells are called, cleared of ambient RNA and assigned to their samples
    # before quality control judges them.
    preprocessing = [
        entry["file"] for entry in sections["scRNA-seq preprocessing and structure"]
    ]
    quality_control = preprocessing.index("tutorials/quality_control.ipynb")
    for step in ("cell_calling", "ambient_rna", "hto_demultiplexing"):
        assert preprocessing.index(f"tutorials/{step}.ipynb") < quality_control, step

    published = _toc_files(toctree)
    for page in published:
        assert (_DOCS_SOURCE / page).is_file(), page
    tutorials = [
        path
        for path in (_DOCS_SOURCE / "tutorials").iterdir()
        if path.suffix in {".md", ".ipynb"}
    ]
    for tutorial in tutorials:
        assert tutorial.relative_to(_DOCS_SOURCE).as_posix() in published


def test_focused_scanpy_and_seurat_guides_are_reachable() -> None:
    toctree = _toc_files(_project()["toc"])
    landing = (_DOCS_SOURCE / "scanpy_and_seurat.md").read_text()

    assert (_DOCS_SOURCE / "scanpy.md").is_file()
    assert (_DOCS_SOURCE / "seurat.md").is_file()
    assert "(scanpy_and_seurat)=" in landing
    assert "[](scanpy.md)" in landing
    assert "[](seurat.md)" in landing
    assert "scanpy.md" in toctree
    assert "seurat.md" in toctree
    assert "scanpy_and_seurat.md" in toctree


def test_agent_pages_are_withheld_and_their_sources_are_retained() -> None:
    project = _project()
    assert "llms.txt" in project["static_files"]
    assert "../build/api" not in project["static_files"]
    assert not _AGENT_PAGES & _toc_files(project["toc"])
    for page in _AGENT_PAGES:
        assert (_DOCS_SOURCE / page).is_file()
        assert any(fnmatch(page, pattern) for pattern in project["exclude"]), page


def test_public_documentation_does_not_link_to_withheld_agent_pages() -> None:
    targets = {page.removesuffix(".md") for page in _AGENT_PAGES}
    targets.update(target.replace("_", "-") for target in list(targets))
    sources = [
        path
        for path in _DOCS_SOURCE.rglob("*")
        if path.suffix in {".md", ".ipynb"}
        and path.relative_to(_DOCS_SOURCE).as_posix() not in _AGENT_PAGES
    ]
    sources.extend([_REPOSITORY_ROOT / "README.md", _DOCS_SOURCE / "llms.txt"])

    for source in sources:
        contents = _source_text(source)
        for target in targets:
            assert target not in contents, (source, target)


def test_installation_uses_one_environment_for_install_and_runtime() -> None:
    contents = (_DOCS_SOURCE / "installation.md").read_text()

    assert "uv venv --python 3.13" in contents
    # Importing DataStore loads the modules that a bare import cytearc defers.
    assert (
        'python -c "from cytearc import DataStore; import cytearc; '
        'print(cytearc.__version__)"' in contents
    )
    assert 'python -c "import cytearc; print' not in contents
    assert "uv pip install jupyterlab\njupyter lab" in contents
    assert "uv run jupyter lab" not in contents
    assert "pywin32" not in contents
    assert contents.index("sudo apt install python3-dev python3-venv") < contents.index(
        "python -m venv .venv"
    )
    assert "## Next steps" in contents


def test_installation_links_match_the_published_route() -> None:
    metadata = tomllib.loads((_REPOSITORY_ROOT / "pyproject.toml").read_text())

    assert (
        metadata["project"]["urls"]["Installation"]
        .rstrip("/")
        .endswith("/installation")
    )
    assert (
        "https://docs.nygen.io/CyteArc/installation"
        in (_REPOSITORY_ROOT / "README.md").read_text()
    )


def test_trajectory_tutorials_use_source_sink_sign_convention() -> None:
    tutorials = (
        "pseudotime.ipynb",
        "fate_mapping.ipynb",
        "lineage_dynamics.ipynb",
        "lineage_curves.ipynb",
        "lineage_tracing.ipynb",
    )

    for tutorial in tutorials:
        contents = _source_text(_DOCS_SOURCE / "tutorials" / tutorial)
        assert "source_sink_vector[source] = -1.0 / source.sum()" in contents
        assert "source_sink_vector[sink] = 1.0 / sink.sum()" in contents


def test_every_linked_doi_has_a_local_citation() -> None:
    # MyST looks up each DOI that references.bib lacks on doi.org during every
    # build, and a strict build fails whenever one lookup does.
    bibliography = (_DOCS_SOURCE / "references.bib").read_text()
    recorded = {
        doi.lower()
        for doi in re.findall(
            r"^\s*doi\s*=\s*\{([^}]+)\}", bibliography, re.IGNORECASE | re.MULTILINE
        )
    }
    excluded = _project()["exclude"]
    linked = {
        match.group(1).rstrip(".,;").lower(): page
        for path in sorted(_DOCS_SOURCE.rglob("*"))
        if path.suffix in {".md", ".ipynb"}
        and not any(
            fnmatch(page := path.relative_to(_DOCS_SOURCE).as_posix(), pattern)
            for pattern in excluded
        )
        for match in _DOI_LINK.finditer(_source_text(path))
    }
    missing = {doi: page for doi, page in linked.items() if doi not in recorded}

    assert linked
    assert not missing, (
        "Add the BibTeX of each DOI to docs/source/references.bib, for example "
        "from `curl -L -H 'Accept: application/x-bibtex' https://doi.org/<doi>`: "
        f"{missing}"
    )


def test_the_notices_open_and_close_each_code_fence_on_a_line_of_its_own() -> None:
    # A license whose last line lacks a line break once swallowed the fence
    # that closes it, and the notices after it rendered as its code.
    notices = (_REPOSITORY_ROOT / "THIRD_PARTY_NOTICES.md").read_text()
    lines = notices.splitlines()
    inline = [
        number for number, line in enumerate(lines, 1) if "```" in line.strip()[3:]
    ]
    fences = [line for line in lines if line.startswith("```")]
    assert not inline, f"Fences that share a line with text, on lines {inline}"
    assert len(fences) % 2 == 0
    assert all(fence == "```" for fence in fences[1::2])


def test_pages_hold_no_em_dashes_or_html_comments() -> None:
    # The site publishes each page's source, so a comment becomes public.
    found = [
        (path.relative_to(_DOCS_SOURCE).as_posix(), mark)
        for path in _pages()
        for mark in ("\u2014", "<!--")
        if mark in _source_text(path)
    ]
    assert not found


_NUMBERED_HEADING = re.compile(
    r"^#{1,6}[ \t]+(?:\d+(?:\.\d+)*[.)]|\d+(?:\.\d+)+|0\d+)(?:[ \t].*)?$",
    re.MULTILINE,
)


def test_numbered_headings_are_told_apart_from_headings_that_open_with_a_number() -> (
    None
):
    numbered = [
        "## 1. Choose datasets",
        "### 2) Select",
        "## 1.2 Topic",
        "## 3.1. Topic",
    ]
    numbered.append("## 01 Introduction")
    named = ["## 10x Genomics libraries", "## 3' RNA counts", "## 2024 releases"]
    named.extend(["## 1.5x faster reads", "## Choose datasets", "    ## 1. In code"])
    assert [bool(_NUMBERED_HEADING.search(text)) for text in numbered] == [True] * 5
    assert [bool(_NUMBERED_HEADING.search(text)) for text in named] == [False] * 6


def test_headings_name_their_sections_without_numbers() -> None:
    # The order of a page already numbers its sections, and a number becomes
    # the start of the heading's anchor.
    found = [
        (path.relative_to(_DOCS_SOURCE).as_posix(), heading.group(0))
        for path in _pages()
        for heading in _NUMBERED_HEADING.finditer(_prose(path))
    ]
    assert not found


def test_every_citation_names_an_entry_of_the_bibliography() -> None:
    # A citation of a removed entry renders as its key, and MyST only warns.
    bibliography = (_DOCS_SOURCE / "references.bib").read_text()
    entries = set(re.findall(r"^@\w+\{([^,\s]+),", bibliography, re.MULTILINE))
    cited = {
        key: path.relative_to(_DOCS_SOURCE).as_posix()
        for path in _pages()
        for key in re.findall(r"(?<![\w@./])@([A-Za-z][\w:-]*\w)", _prose(path))
    }
    assert cited
    assert {key: page for key, page in cited.items() if key not in entries} == {}


def test_every_figure_of_a_built_notebook_has_a_description() -> None:
    # The build gives each figure its description as alt text, and refuses a
    # figure without one; the description lives in the cell's metadata.
    excluded = _project()["exclude"]
    undescribed = []
    for path in _pages():
        page = path.relative_to(_DOCS_SOURCE).as_posix()
        if path.suffix != ".ipynb" or any(fnmatch(page, rule) for rule in excluded):
            continue
        for cell in json.loads(path.read_text())["cells"]:
            outputs = cell.get("outputs", [])
            figures = [
                o
                for o in outputs
                if any(k.startswith("image/") for k in o.get("data", {}))
            ]
            texts = cell["metadata"].get("figure_descriptions", [])
            if len(figures) != len(texts) or not all(str(t).strip() for t in texts):
                undescribed.append((page, cell.get("id")))
    assert not undescribed


def test_committed_notebooks_match_the_code_they_executed() -> None:
    # The build refuses a notebook whose code changed after it ran. Checking
    # here finds such a notebook without a full build, excluded pages included.
    pytest.importorskip("jupytext")
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("yaml")
    from docs.build_docs import validate_execution

    checked = 0
    for path in _pages():
        if path.suffix != ".ipynb":
            continue
        notebook = nbformat.read(path, as_version=4)
        if "executed_code_sha256" not in notebook.metadata:
            continue
        validate_execution(notebook, path.relative_to(_DOCS_SOURCE))
        checked += 1
    assert checked


def test_api_pages_link_labels_through_the_ref_role() -> None:
    # Sphinx renders a Markdown link to a bare label, such as
    # [text](cell_aligned_kinds), as a link to a missing page.
    bare = re.compile(r"\[[^\]]+\]\(([^)\s/.#:]+)\)")
    found = [
        (path.name, target)
        for path in sorted((_DOCS_SOURCE / "reference" / "api").glob("*.md"))
        for target in bare.findall(_prose(path))
    ]
    assert not found


def test_links_to_a_section_of_another_page_find_it() -> None:
    # A label above a heading takes the place of the heading's words as its
    # anchor, so a link to the words finds no target, as the build warns.
    link = re.compile(r"\]\(([^)\s#:]+\.(?:md|ipynb))#([^)\s]+)\)")
    missing = [
        (path.relative_to(_DOCS_SOURCE).as_posix(), f"{file}#{anchor}")
        for path in _pages()
        for file, anchor in link.findall(_prose(path))
        if anchor not in _anchors((path.parent / file).resolve())
    ]
    assert not missing


def test_links_within_a_built_page_name_a_label() -> None:
    # MyST warns of a link to a heading's words on its own page, and a label
    # names the heading whatever its words become.
    excluded = _project()["exclude"]
    unlabeled = []
    for path in _pages():
        page = path.relative_to(_DOCS_SOURCE).as_posix()
        if any(fnmatch(page, rule) for rule in excluded):
            continue
        text = _prose(path)
        labels = set(re.findall(r"^\(([^)\s]+)\)=\s*$", text, re.MULTILINE))
        unlabeled += [
            (page, anchor)
            for anchor in re.findall(r"\]\(#([^)\s]+)\)", text)
            if anchor not in labels
        ]
    assert not unlabeled


def test_every_ref_names_a_label_of_the_documentation() -> None:
    # A {ref} to a label that no page defines renders as plain text, which
    # the build only warns of.
    labels = {
        label
        for path in _pages()
        for label in re.findall(r"^\(([^)\s]+)\)=\s*$", _source_text(path), re.M)
    }
    refs = [
        (path.relative_to(_DOCS_SOURCE).as_posix(), target)
        for path in _pages()
        for target in re.findall(
            r"\{ref\}`(?:[^`<]*<)?([^`<>]+)>?`", _source_text(path)
        )
    ]
    assert refs
    assert [(page, target) for page, target in refs if target not in labels] == []


def test_the_neighbor_search_method_is_labeled_in_us_spelling() -> None:
    anchors = _anchors(_DOCS_SOURCE / "reference" / "methods.md")
    assert "neighbor_search" in anchors
    assert "neighbour_search" not in anchors


def test_labels_of_built_pages_stay_apart_once_normalized() -> None:
    # MyST writes a label's underscores as hyphens, so (a_b)= beside (a-b)= is
    # one label twice, which the build warns of.
    excluded = _project()["exclude"]
    labels = [
        label.lower().replace("_", "-")
        for path in _pages()
        if not any(
            fnmatch(path.relative_to(_DOCS_SOURCE).as_posix(), rule)
            for rule in excluded
        )
        for label in re.findall(r"^\(([^)\s]+)\)=\s*$", _prose(path), re.MULTILINE)
    ]
    assert len(labels) == len(set(labels))


# Tutorials describe a computed result by what identifies it ("the cluster that
# expresses CD79A"), never by the number a particular execution gave it, because
# a rebuilt store numbers its clusters, modules, clones and states differently.
_COMPUTED_LABEL_NUMBER = re.compile(
    r"(?<![A-Za-z])"
    r"(?:clusters?|modules?|clones?|clonotypes?|states?|communit(?:y|ies))"
    r"(?:[\s_]|\s*==\s*|\.eq\(\s*)[\"']?"
    r"\d+(?![\d.]*\d)(?!,\d{3})",
    re.IGNORECASE,
)


def _computed_label_numbers(text: str) -> list[str]:
    """The cluster, module, clone and state numbers that a text quotes."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return [match[0] for match in _COMPUTED_LABEL_NUMBER.finditer(text)]


def _tutorial_texts(path: Path) -> list[str]:
    """The Markdown cells and the figure descriptions of a notebook."""
    cells = json.loads(path.read_text())["cells"]
    texts = ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]
    for cell in cells:
        texts.extend(cell.get("metadata", {}).get("figure_descriptions", []))
    return texts


@pytest.mark.parametrize(
    "text",
    [
        "T-cell clusters 3 and 4 hold 13 and 14 of them.",
        "Cluster 2 holds classical CD14 monocytes.",
        "Group the cells, then look at the largest, cluster 1.",
        "The Neurog3 module, module 5 with 1,229 genes, peaks first.",
        "so `clonotype_5` holds four cells with that alpha chain",
        "Four clones carry the variant: clone_1 carries it alone.",
        "Mark the cells of run cluster 5 in a new Boolean column.",
        "The Ductal and Ngn3 high EP states 2 and 3 drain the walk.",
        "Split it with `in_cluster_7 = cluster == 7`.",
        'keep `clusters.eq("3")` as the mask',
        "UMAP colored by the 12 saved clusters. NK cluster 5 sits below it.",
        "Cluster\n7 is mostly G2M.",
    ],
)
def test_computed_label_numbers_are_found(text: str) -> None:
    assert _computed_label_numbers(text)


@pytest.mark.parametrize(
    "text",
    [
        "Cluster the cells with `resolution=1.0`.",
        "Cluster 3,948 human peripheral blood mononuclear cells (PBMCs).",
        "The 12 clusters at resolution 0.5 and `n_clusters=12`.",
        "The default `min_cluster_size=3` applies.",
        "Each cluster has its own color; the module that holds Neurog3 peaks first.",
        "The cluster that expresses CD79A, and the largest clone.",
        "State 2.5 is not a label, and a state vector has 10 entries.",
        "The cluster of 25 cells, then the module of 1,229 genes.",
        "Run the clusterer 5 times on 10 PCs of the 2,700 cells.",
        "```python\nds.clusters.select(cluster=3)\n```",
    ],
)
def test_computed_label_numbers_ignore_parameters_and_prose_numbers(
    text: str,
) -> None:
    assert _computed_label_numbers(text) == []


def test_computed_label_numbers_name_each_quote() -> None:
    quoted = _computed_label_numbers("Cluster 1 and cluster 10 beside clone_4.")
    assert quoted == ["Cluster 1", "cluster 10", "clone_4"]


def test_tutorial_texts_include_figure_descriptions(tmp_path: Path) -> None:
    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": ["Prose.\n", "More."], "metadata": {}},
            {
                "cell_type": "code",
                "source": ["cluster_3 = 1"],
                "metadata": {"figure_descriptions": ["Left, cluster 3 on top."]},
            },
        ]
    }
    path = tmp_path / "page.ipynb"
    path.write_text(json.dumps(notebook))

    assert _tutorial_texts(path) == ["Prose.\nMore.", "Left, cluster 3 on top."]


def test_tutorials_do_not_quote_computed_label_numbers() -> None:
    quoted = {
        path.relative_to(_DOCS_SOURCE).as_posix(): hits
        for path in _pages()
        if path.suffix == ".ipynb"
        if (
            hits := [
                hit
                for text in _tutorial_texts(path)
                for hit in _computed_label_numbers(text)
            ]
        )
    }

    assert quoted == {}, (
        "Describe a cluster, module, clone or state by what identifies it, not by "
        "the number of one execution; see 'Add a tutorial' in contributing.md."
    )


# Code selects a computed cluster, module, clone or state by what identifies it,
# such as the cluster that expresses a marker, never by the number one execution
# gave it: such a number keeps working on a rebuilt store and selects other cells.
_LABEL_NOUNS = frozenset(
    {
        "cluster",
        "clusters",
        "leiden",
        "paris",
        "module",
        "modules",
        "clone",
        "clones",
        "clonotype",
        "clonotypes",
        "state",
        "states",
        "community",
        "communities",
    }
)
# A name of labels ends in a label noun, as in cell_clusters, or in a label
# noun and one of these words, as in cluster_values.
_LABEL_SUFFIXES = frozenset({"values", "labels", "label", "ids", "id"})
# Words that make a name a count or summary of labels, such as n_clusters or
# clusters_per_type, rather than the labels themselves.
_SUMMARY_WORDS = frozenset({"n", "by", "per", "size", "sizes", "count", "counts"})
# Calls that reduce labels to a number, such as len(clusters) or labels.sum().
_REDUCERS = frozenset(
    {"len", "sum", "mean", "max", "min", "any", "all", "count", "nunique", "size"}
)
_SELECTING_KEYWORDS = frozenset({"include", "groups", "group_id"})
_COMPARING_METHODS = frozenset({"eq", "ne", "isin"})
_LABEL_COMPARISONS = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)


def _is_label_literal(node: ast.expr) -> bool:
    """Whether a node types label numbers: an integer, a text of digits, or a collection of them."""
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        return bool(node.elts) and all(_is_label_literal(item) for item in node.elts)
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
        return False
    return isinstance(node.value, int) or (
        isinstance(node.value, str) and node.value.isdecimal()
    )


def _name_kind(name: str) -> str | None:
    """Whether a name or key reads as labels, as a summary of them, or as neither."""
    words = [word for word in re.split(r"[^a-z0-9]+", name.lower()) if word]
    if set(words) & _SUMMARY_WORDS:
        return "summary"
    if words and (
        words[-1] in _LABEL_NOUNS
        or (
            len(words) > 1
            and words[-1] in _LABEL_SUFFIXES
            and words[-2] in _LABEL_NOUNS
        )
    ):
        return "labels"
    return None


def _names_labels(node: ast.expr) -> bool:
    """Whether an expression holds labels, such as cluster_values or run["clusters"].

    The outermost name decides: clusters["WNN"] holds labels, while
    len(clusters), clusters_per_type[mask] and table["clusters led"] do not. A
    subscript that is not a text key selects from what it subscripts, and a call
    that reduces nothing passes on the labels of its object or first argument.
    """
    if isinstance(node, ast.Name):
        return _name_kind(node.id) == "labels"
    if isinstance(node, ast.Attribute):
        kind = _name_kind(node.attr)
        return kind == "labels" if kind is not None else _names_labels(node.value)
    if isinstance(node, ast.Subscript):
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            kind = _name_kind(key.value)
            if kind is not None:
                return kind == "labels"
        return _names_labels(node.value)
    if not isinstance(node, ast.Call):
        return False
    function = node.func
    if isinstance(function, ast.Attribute):
        called = function.attr
    elif isinstance(function, ast.Name):
        called = function.id
    else:
        called = None
    if called in _REDUCERS:
        return False
    if any(
        isinstance(argument, ast.Constant)
        and isinstance(argument.value, str)
        and _name_kind(argument.value) == "labels"
        for argument in node.args
    ):
        return True
    if isinstance(function, ast.Attribute) and _names_labels(function.value):
        return True
    return bool(node.args) and _names_labels(node.args[0])


def _typed_label_literals(source: str) -> list[str]:
    """The code that selects or compares labels by typed numbers."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare):
            if not all(isinstance(op, _LABEL_COMPARISONS) for op in node.ops):
                continue
            operands = [node.left, *node.comparators]
            literals = [operand for operand in operands if _is_label_literal(operand)]
            if literals and any(
                _names_labels(operand)
                for operand in operands
                if operand not in literals
            ):
                found.append(ast.get_source_segment(source, node))
        elif isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg in _SELECTING_KEYWORDS and _is_label_literal(
                    keyword.value
                ):
                    found.append(ast.get_source_segment(source, keyword))
            function = node.func
            if not isinstance(function, ast.Attribute):
                continue
            if function.attr == "isin" and len(node.args) == 2:
                compared, values = node.args
            elif function.attr in _COMPARING_METHODS and len(node.args) == 1:
                compared, values = function.value, node.args[0]
            else:
                continue
            if _is_label_literal(values) and _names_labels(compared):
                found.append(ast.get_source_segment(source, node))
    return [segment for segment in found if segment is not None]


@pytest.mark.parametrize(
    "source",
    [
        "in_cluster_7 = cluster == 7",
        "selected = cluster_values != 5",
        'in_cluster_3 = clusters.eq("3")',
        "lymphocytes = np.isin(cell_clusters, [1, 3, 4, 6])",
        'split = pd.crosstab(wnn, snn).loc[run["clusters"].isin([10, 14])]',
        'shown = "3" in cluster_labels',
        'top = ds.markers.load(marker=markers, group_id="2")',
        'cells = ds.select_cells(run["clusters"], include=["3", "5"])',
        "plot = ds.plots.violin(features=genes, groups=[1, 2])",
        "kept = modules[modules == 4]",
        'first = clones.loc[clones["clone"] == "1"]',
        'mask = clusters["WNN"] == 10',
        'mask = run.cells.fetch("clusters") == 3',
        "mask = clusters.astype(str) == '3'",
        "mask = pd.Series(cluster_labels) == 4",
        "kept = cluster_values not in (1, 2)",
    ],
)
def test_typed_label_literals_are_found(source: str) -> None:
    assert _typed_label_literals(source)


@pytest.mark.parametrize(
    "source",
    [
        "pd.Series(strength == 1).mean()",
        "unmeasured = used_by_cluster.index[used_by_cluster == 0]",
        "assert n_clusters == 12",
        "assert cluster_sizes.min() > 10",
        "cells = ds.select_cells(doublets, include=[False])",
        'cells = ds.select_cells(receptors, include=["TCR"])',
        'plot = ds.plots.violin(features=genes, groups=["control", *shown])',
        "top = ds.markers.load(marker=markers, group_id=largest)",
        "in_g2m_cluster = cluster == g2m_cluster",
        "ok = response.status == 206",
        'assert set(unpaired["batch"].astype(str)) == {"2", "3"}',
        "run = ds.clusters.leiden(resolution=1.0)",
        "first = rows.loc[[1, 2, 3]]",
        "assert len(nk_clusters) == 2",
        "assert (snn == snn[cluster]).sum() == 1",
        "assert (clusters_per_type[one_cluster_types] == 1).all()",
        'assert (on_10_pcs["clusters led"] == 0).any()',
        'assert (plot.tables["clones"]["n_early_cells"] == 0).any()',
        'assert cluster_evidence[("used", name)] == 0',
        "assert strength[chosen == clusters_of(name)].min() == 1",
        "assert clusters_led > 1",
    ],
)
def test_typed_label_literals_ignore_names_counts_and_other_values(source: str) -> None:
    assert _typed_label_literals(source) == []


def test_typed_label_literals_name_each_selection() -> None:
    source = 'a = cluster == 7\nb = ds.select_cells(c, include=["2"])\n'
    assert _typed_label_literals(source) == ["cluster == 7", 'include=["2"]']


def test_tutorial_code_selects_no_label_by_typed_number() -> None:
    typed = {}
    for path in _pages():
        if path.suffix != ".ipynb":
            continue
        cells = json.loads(path.read_text())["cells"]
        for index, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if hits := _typed_label_literals(source):
                typed[f"{path.relative_to(_DOCS_SOURCE).as_posix()}[{index}]"] = hits

    assert typed == {}, (
        "Select a cluster, module, clone or state in code by what identifies it, "
        "such as the cluster where a marker peaks, not by the number of one "
        "execution; see 'Add a tutorial' in contributing.md."
    )
