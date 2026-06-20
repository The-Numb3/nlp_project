"""Generate the conversation-grounded QA and action-planning datasets.

The generated files follow the immutable interfaces consumed by train.py,
eval.py, and utils/validate_data.py.  The catalogue is intentionally static so
that regeneration is deterministic and every reference answer can be reviewed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


DOMAIN_TOPICS = {
    "database": [
        (
            "Functional dependencies and redundancy",
            "whether a functional dependency itself duplicates data",
            "the connection between functional dependencies, update anomalies, and normalization",
            "poor schema design causes redundancy",
            [
                "functional dependency redundancy update anomalies normalization",
                "functional dependency determinant database schema examples",
                "normal forms remove insertion update deletion anomalies",
            ],
        ),
        (
            "BCNF and 3NF",
            "why a schema can satisfy 3NF but still violate BCNF",
            "the stronger BCNF determinant rule and the dependency-preservation trade-off",
            "BCNF may sacrifice dependency preservation",
            [
                "BCNF definition every determinant superkey",
                "3NF versus BCNF dependency preservation example",
                "BCNF decomposition lossless join dependency preservation",
            ],
        ),
        (
            "Lossless join and dependency preservation",
            "whether every useful decomposition has both desirable properties",
            "why lossless reconstruction and local dependency checking are separate guarantees",
            "lossless but not dependency preserving",
            [
                "lossless join decomposition definition database normalization",
                "dependency preserving decomposition definition example",
                "lossless join versus dependency preservation difference",
            ],
        ),
        (
            "Attribute closure and candidate keys",
            "how to tell whether a determinant is a key",
            "using attribute closure to identify superkeys and minimal candidate keys",
            "minimal superkey by attribute closure",
            [
                "attribute closure algorithm functional dependencies",
                "candidate key minimal superkey definition",
                "find candidate keys using closure worked example",
            ],
        ),
        (
            "Multivalued dependencies and 4NF",
            "why independent multi-valued facts create repeated combinations",
            "how multivalued dependencies motivate fourth normal form decomposition",
            "4NF requires superkey determinants",
            [
                "multivalued dependency independent facts redundancy example",
                "fourth normal form 4NF definition superkey",
                "4NF decomposition lossless join example",
            ],
        ),
        (
            "Join dependencies and 5NF",
            "why some redundancy appears only across three or more projections",
            "the role of join dependencies in fifth normal form",
            "5NF join dependencies from candidate keys",
            [
                "join dependency fifth normal form definition",
                "5NF three way join dependency example",
                "projection join normal form redundancy",
            ],
        ),
        (
            "Normalization anomalies",
            "why one table can produce insertion, update, and deletion problems",
            "how repeated facts create the three classic modification anomalies",
            "redundancy causes modification anomalies",
            [
                "database insertion update deletion anomalies examples",
                "normalization redundancy modification anomalies",
                "relation decomposition anomalies database design",
            ],
        ),
        (
            "Minimal covers and 3NF synthesis",
            "why functional dependencies are simplified before synthesis",
            "how a minimal cover feeds the dependency-preserving 3NF synthesis algorithm",
            "minimal cover 3NF synthesis",
            [
                "minimal canonical cover functional dependencies algorithm",
                "3NF synthesis algorithm dependency preserving",
                "remove extraneous attributes redundant dependencies minimal cover",
            ],
        ),
        (
            "SQL null and three-valued logic",
            "why a comparison with NULL does not behave like ordinary equality",
            "UNKNOWN in SQL three-valued logic and the correct use of IS NULL",
            "NULL comparisons yield UNKNOWN",
            [
                "SQL NULL three valued logic UNKNOWN",
                "SQL equals NULL versus IS NULL",
                "WHERE clause UNKNOWN filtered SQL",
            ],
        ),
        (
            "Conflict serializability and two-phase locking",
            "how locking relates to serial execution",
            "the relationship among precedence graphs, conflict serializability, and strict 2PL",
            "strict 2PL prevents cascading aborts",
            [
                "conflict serializability precedence graph cycle",
                "strict two phase locking guarantees",
                "strict 2PL cascading aborts recoverability",
            ],
        ),
    ],
    "llm_agent": [
        (
            "ReAct reasoning and acting",
            "why an agent alternates model reasoning with tool calls",
            "how observations from tools update the next reasoning step",
            "reasoning action observation loop",
            [
                "ReAct language model reasoning acting observations paper",
                "ReAct agent loop tool use architecture",
                "ReAct versus chain of thought external actions",
            ],
        ),
        (
            "Tool schemas and validation",
            "why a tool description is not enough to ensure a safe call",
            "using typed schemas and runtime validation at the tool boundary",
            "validate tool arguments before execution",
            [
                "LLM tool calling JSON schema argument validation",
                "structured tool inputs runtime validation agents",
                "tool calling invalid arguments security boundary",
            ],
        ),
        (
            "Agent evaluation harnesses",
            "why final-answer accuracy alone hides planning failures",
            "separating planner, tool, trajectory, and final-answer measurements",
            "evaluate trajectories and tool use",
            [
                "LLM agent evaluation trajectory tool use metrics",
                "agent benchmark final answer versus process evaluation",
                "evaluate planner tool executor separately",
            ],
        ),
        (
            "Indirect prompt injection",
            "how instructions embedded in retrieved content can redirect an agent",
            "treating tool output as untrusted data and enforcing instruction hierarchy",
            "retrieved content is untrusted data",
            [
                "indirect prompt injection retrieved web content agents",
                "LLM tool output untrusted data instruction hierarchy",
                "prompt injection defenses least privilege tool agents",
            ],
        ),
        (
            "Deterministic decoding",
            "why repeated model runs can still differ",
            "the limits of temperature zero, greedy decoding, and reproducibility",
            "greedy decoding is not deterministic",
            [
                "LLM greedy decoding temperature zero deterministic",
                "language model reproducibility nondeterminism GPU",
                "deterministic evaluation decoding settings",
            ],
        ),
        (
            "Context windows and chunking",
            "why simply filling the entire context window can hurt an agent",
            "balancing relevant context, chunk boundaries, and attention dilution",
            "retrieval still matters with long context",
            [
                "long context LLM lost in the middle retrieval",
                "context window chunking relevant context selection",
                "attention dilution long context language models",
            ],
        ),
        (
            "Retries and idempotency",
            "why retrying a failed tool call can duplicate a side effect",
            "combining bounded retries with idempotency keys and error classification",
            "idempotency prevents duplicate tool actions",
            [
                "idempotency keys retry side effects API",
                "agent tool retry transient permanent errors",
                "exponential backoff idempotent operations",
            ],
        ),
        (
            "Planner-executor separation",
            "why one model call should not always plan and act at once",
            "the observability and control benefits of separating planning from execution",
            "separate planning from execution",
            [
                "LLM planner executor architecture agents",
                "plan and execute agents benefits limitations",
                "separate planning execution observability tool use",
            ],
        ),
        (
            "Structured output validation",
            "why valid-looking JSON can still violate an application contract",
            "syntax parsing, schema validation, and semantic validation as distinct checks",
            "schema and semantic validation",
            [
                "LLM structured output JSON schema validation",
                "syntactic semantic validation generated JSON",
                "repair retry invalid structured model output",
            ],
        ),
        (
            "Agent tracing and observability",
            "what must be recorded to debug a multi-step run",
            "capturing prompts, tool calls, latency, errors, and correlation identifiers",
            "correlate model and tool events",
            [
                "LLM agent tracing observability tool calls",
                "agent telemetry trace correlation id latency errors",
                "debug multi step AI agent traces",
            ],
        ),
    ],
    "knowledge_management": [
        (
            "Links and tags in Obsidian",
            "when a relationship should be a link instead of a tag",
            "using links for semantic relationships and tags for broad classification",
            "links express relationships",
            [
                "Obsidian links versus tags knowledge management",
                "Obsidian internal links backlinks tags use cases",
                "personal knowledge management semantic links taxonomy tags",
            ],
        ),
        (
            "Atomic notes",
            "why very large notes become difficult to reuse",
            "the benefits and limits of keeping one durable idea per note",
            "atomic notes need context",
            [
                "atomic notes one idea zettelkasten",
                "atomic notes benefits limitations context",
                "Obsidian atomic notes linking workflow",
            ],
        ),
        (
            "YAML frontmatter",
            "which metadata belongs in a note header",
            "using stable typed properties for status, sources, dates, and aliases",
            "stable structured frontmatter metadata",
            [
                "Obsidian YAML frontmatter properties metadata",
                "Obsidian properties types aliases tags dates",
                "knowledge base metadata schema frontmatter best practices",
            ],
        ),
        (
            "Maps of content",
            "how to navigate a collection without relying on folders alone",
            "using a curated map of content as an evolving index of related notes",
            "curated map of content",
            [
                "map of content MOC note taking definition",
                "Obsidian MOC navigation curated links",
                "maps of content versus folders tags",
            ],
        ),
        (
            "Backlinks and unlinked mentions",
            "whether backlinks automatically create meaningful knowledge",
            "distinguishing explicit links, backlinks, and unlinked textual mentions",
            "backlinks differ from unlinked mentions",
            [
                "Obsidian backlinks unlinked mentions difference",
                "Obsidian backlink pane linked mentions",
                "knowledge graph backlinks meaningful connections",
            ],
        ),
        (
            "Templates and Dataview",
            "how consistent properties support dynamic indexes",
            "separating template-based capture from Dataview-based querying",
            "templates capture Dataview queries metadata",
            [
                "Obsidian Templates plugin properties workflow",
                "Obsidian Dataview query metadata notes",
                "Obsidian templates versus Dataview roles",
            ],
        ),
        (
            "Sync conflicts",
            "why editing the same note on two devices can create conflicts",
            "the difference between synchronization, backup, and conflict resolution",
            "sync is not backup",
            [
                "Obsidian sync conflicts multiple devices",
                "file synchronization versus backup difference",
                "markdown vault version control conflict resolution",
            ],
        ),
        (
            "Source metadata and provenance",
            "how an archived claim can remain verifiable later",
            "recording source URL, author, retrieval date, and claim-level context",
            "source provenance enables verification",
            [
                "knowledge management note source provenance metadata",
                "citation metadata URL author access date notes",
                "claim provenance personal knowledge base",
            ],
        ),
        (
            "Graph density",
            "why adding links everywhere can make the graph less useful",
            "favoring meaningful typed connections over indiscriminate link volume",
            "meaningful links over link density",
            [
                "knowledge graph link density noise personal knowledge management",
                "Obsidian graph meaningful links versus link clutter",
                "typed relationships knowledge graph quality",
            ],
        ),
        (
            "Daily and permanent notes",
            "how fleeting daily capture becomes reusable knowledge",
            "reviewing daily notes and promoting durable ideas into permanent notes",
            "distill daily notes into permanent notes",
            [
                "daily notes permanent notes workflow Obsidian",
                "zettelkasten fleeting notes permanent notes review",
                "progressive knowledge distillation daily notes",
            ],
        ),
    ],
    "browser_automation": [
        (
            "Manifest V3 service-worker lifecycle",
            "why extension background state disappears unexpectedly",
            "designing for an event-driven service worker that can be terminated",
            "persist state outside the service worker",
            [
                "Chrome extensions Manifest V3 service worker lifecycle termination",
                "Chrome extension service worker persist state storage",
                "Manifest V3 background service worker event driven architecture",
            ],
        ),
        (
            "Content scripts and background workers",
            "which extension component can access page DOM and privileged APIs",
            "separating page interaction from extension-wide coordination",
            "content scripts manipulate page DOM",
            [
                "Chrome extension content scripts service worker difference",
                "content script DOM access extension APIs isolated world",
                "Manifest V3 architecture content background messaging",
            ],
        ),
        (
            "Extension permissions",
            "why broad host access creates review and security costs",
            "using least privilege, optional permissions, and narrow host patterns",
            "request only necessary extension permissions",
            [
                "Chrome extension least privilege permissions host_permissions",
                "Manifest V3 optional permissions request",
                "Chrome Web Store broad host permissions security",
            ],
        ),
        (
            "Extension messaging",
            "how a content script asks a service worker to perform work",
            "message passing, asynchronous responses, and context boundaries",
            "extension contexts use message passing",
            [
                "Chrome extensions message passing content script service worker",
                "chrome runtime sendMessage asynchronous response",
                "Manifest V3 messaging context boundaries",
            ],
        ),
        (
            "Extension storage",
            "which storage mechanism should hold settings and cached state",
            "comparing chrome.storage areas with page localStorage and in-memory globals",
            "use chrome.storage for durable state",
            [
                "Chrome extension storage local sync session differences",
                "Manifest V3 service worker localStorage unavailable",
                "chrome.storage quotas extension settings state",
            ],
        ),
        (
            "Content security policy",
            "why an extension cannot freely execute remote scripts",
            "how Manifest V3 CSP and remote-code restrictions shape implementation",
            "package executable code locally",
            [
                "Manifest V3 content security policy remote code restriction",
                "Chrome extensions remotely hosted code prohibited",
                "extension_pages CSP Manifest V3",
            ],
        ),
        (
            "Isolated and main worlds",
            "why a content script cannot directly see page JavaScript variables",
            "the security boundary between isolated-world scripts and the page main world",
            "isolated world shares DOM only",
            [
                "Chrome content scripts isolated world main world",
                "content script access page JavaScript variables",
                "Chrome scripting execution world MAIN ISOLATED",
            ],
        ),
        (
            "Navigation events",
            "whether tab updates are enough to detect every navigation",
            "choosing between tabs events and webNavigation for navigation-specific details",
            "webNavigation provides precise navigation events",
            [
                "Chrome extensions webNavigation versus tabs onUpdated",
                "single page application navigation extension events",
                "webNavigation API event sequence Manifest V3",
            ],
        ),
        (
            "Robust automation waits",
            "why fixed sleep durations make browser automation flaky",
            "waiting for observable page states and using resilient selectors",
            "wait for explicit page conditions",
            [
                "browser automation explicit waits versus fixed sleep",
                "Playwright auto waiting resilient locators",
                "web automation flaky tests dynamic page conditions",
            ],
        ),
        (
            "Offscreen documents",
            "how a service worker handles work that requires a DOM",
            "using an offscreen document only for supported DOM-dependent extension tasks",
            "offscreen document for DOM tasks",
            [
                "Chrome extensions offscreen document API use cases",
                "Manifest V3 service worker DOM unavailable offscreen",
                "chrome.offscreen reasons lifecycle",
            ],
        ),
    ],
    "openai_rag": [
        (
            "Embeddings and generation",
            "why an embedding model cannot write the final answer",
            "separating semantic retrieval representations from generative synthesis",
            "embeddings retrieve models generate",
            [
                "embeddings versus generative language model retrieval",
                "embedding vectors semantic similarity search",
                "RAG retrieval embeddings answer generation roles",
            ],
        ),
        (
            "Chunk size and overlap",
            "why one fixed chunking rule does not work for every corpus",
            "balancing semantic completeness, retrieval precision, and duplicated context",
            "chunk overlap trades context and precision",
            [
                "RAG chunk size overlap retrieval tradeoff",
                "document chunking semantic boundaries embeddings",
                "evaluate chunking strategy retrieval precision recall",
            ],
        ),
        (
            "Hybrid retrieval",
            "why vector search can miss an exact identifier",
            "combining lexical and dense retrieval for complementary matching behavior",
            "hybrid lexical and dense retrieval",
            [
                "hybrid search BM25 dense vector retrieval",
                "lexical versus semantic search exact identifiers",
                "hybrid retrieval reciprocal rank fusion RAG",
            ],
        ),
        (
            "Reranking",
            "why nearest-neighbor results are not always the best final context",
            "using a stronger relevance model after broad initial retrieval",
            "rerank a smaller candidate set",
            [
                "RAG reranking retrieved candidates cross encoder",
                "bi encoder retrieval versus cross encoder reranker",
                "reranking improves retrieval relevance context",
            ],
        ),
        (
            "Vector similarity metrics",
            "whether cosine similarity and dot product are interchangeable",
            "matching the distance metric to embedding normalization and index configuration",
            "normalization aligns cosine and dot product",
            [
                "cosine similarity dot product normalized embeddings",
                "vector database distance metric embedding model",
                "Euclidean cosine dot product nearest neighbor search",
            ],
        ),
        (
            "Metadata filtering",
            "how to prevent retrieval from mixing tenants or obsolete documents",
            "applying access, time, and document-type constraints alongside vector search",
            "metadata filters enforce structured constraints",
            [
                "vector search metadata filtering RAG",
                "multi tenant RAG access control metadata filters",
                "retrieval date document type filters vector database",
            ],
        ),
        (
            "Grounding and citations",
            "why attaching a URL does not prove every generated claim",
            "linking individual claims to supporting retrieved passages",
            "citations must support individual claims",
            [
                "RAG claim level citation grounding",
                "evaluate citation correctness support generated claims",
                "retrieval augmented generation attribution sources",
            ],
        ),
        (
            "RAG evaluation",
            "why a fluent answer can hide a retrieval failure",
            "measuring retrieval quality, groundedness, and answer correctness separately",
            "separate retrieval grounding and answer metrics",
            [
                "RAG evaluation retrieval relevance groundedness metrics",
                "evaluate retriever and generator separately RAG",
                "faithfulness answer correctness context relevance",
            ],
        ),
        (
            "Prompt caching",
            "when repeated prompt prefixes can reduce latency and cost",
            "the distinction between cacheable shared prefixes and changing request content",
            "prompt caching reuses stable prefixes",
            [
                "LLM prompt caching repeated prefix requirements",
                "prompt cache latency cost stable prefix",
                "API prompt caching dynamic content placement",
            ],
        ),
        (
            "Rate limits and backoff",
            "how a client should react to transient API throttling",
            "using exponential backoff, jitter, bounded retries, and request accounting",
            "bounded exponential backoff with jitter",
            [
                "API rate limit exponential backoff jitter retries",
                "HTTP 429 Retry-After client handling",
                "LLM API rate limits request token accounting",
            ],
        ),
    ],
}


TEST_SPECS = {
    "database": [
        (
            "Conversation log:\nThe user thought any functional dependency automatically means duplicated rows. They then asked why BCNF decomposes on a determinant that is not a superkey.\n\nBuild an archive-ready knowledge card connecting functional dependencies, redundancy, the BCNF condition, and lossless decomposition.",
            "every determinant is a superkey",
            [
                "functional dependency constraint versus redundancy database",
                "BCNF non trivial functional dependency determinant superkey",
                "BCNF decomposition lossless join algorithm",
                "BCNF decomposition dependency preservation limitation",
            ],
        ),
        (
            "Conversation log:\nThe user wants a normalization rule that keeps constraints locally checkable. They also want to know why a stricter normal form might lose that property.\n\nCreate a knowledge card comparing 3NF synthesis with BCNF decomposition, including losslessness and dependency preservation.",
            "3NF synthesis preserves dependencies",
            [
                "3NF synthesis lossless dependency preserving guarantee",
                "BCNF decomposition lossless not dependency preserving example",
                "3NF versus BCNF determinant conditions",
                "minimal cover 3NF synthesis algorithm",
            ],
        ),
        (
            "Conversation log:\nA student decomposed a student-hobby-language table using ordinary functional dependencies but combinations still repeat. They suspect the facts are independent.\n\nWrite an archive card explaining multivalued dependencies, 4NF, and why the decomposition is lossless.",
            "independent multivalued facts require 4NF",
            [
                "student hobby language multivalued dependency example",
                "4NF non trivial multivalued dependency superkey",
                "4NF decomposition lossless proof intersection",
                "functional dependency versus multivalued dependency",
            ],
        ),
        (
            "Conversation log:\nThe user can compute attribute closures but is unsure how that helps test a proposed decomposition. They asked about both keys and preserved constraints.\n\nBuild a card linking closure, candidate keys, projected dependencies, and dependency preservation.",
            "closure does not prove dependency preservation",
            [
                "attribute closure candidate key algorithm",
                "project functional dependencies onto decomposed relations",
                "dependency preservation closure union projected dependencies",
                "lossless join versus dependency preservation tests",
            ],
        ),
        (
            "Conversation log:\nTwo transactions pass a simple timing test but sometimes deadlock under locking. The user asked whether deadlock means the result is not serializable.\n\nCreate a knowledge card relating conflict serializability, precedence graphs, strict 2PL, and deadlocks.",
            "strict 2PL can deadlock",
            [
                "strict two phase locking conflict serializability guarantee",
                "two phase locking deadlock example",
                "precedence graph conflict serializable acyclic",
                "deadlock versus non serializable schedule",
            ],
        ),
        (
            "Conversation log:\nThe user is considering denormalizing a read-heavy schema after removing update anomalies. They want to preserve correctness without losing performance gains.\n\nWrite an archive card connecting normalization, denormalization, constraints, and materialized views.",
            "denormalization requires consistency maintenance",
            [
                "database denormalization controlled redundancy tradeoffs",
                "denormalization consistency constraints update anomalies",
                "materialized views versus denormalized tables maintenance",
                "normalized schema read performance joins",
            ],
        ),
    ],
    "llm_agent": [
        (
            "Conversation log:\nAn agent invents tool arguments and then retries the same side-effecting call after a timeout. The user wants the planner to remain flexible without duplicating actions.\n\nBuild a card connecting tool schemas, runtime validation, retries, and idempotency.",
            "validated arguments and idempotent retries",
            [
                "LLM tool calling schema runtime validation",
                "idempotency key side effect retry timeout",
                "agent tool errors transient permanent retry policy",
                "bounded exponential backoff duplicate operations",
            ],
        ),
        (
            "Conversation log:\nA web-enabled agent followed instructions hidden inside a retrieved page. The system prompt said to summarize the page, not obey it.\n\nCreate a knowledge card linking indirect prompt injection, trust boundaries, least privilege, and output sanitization.",
            "tool output is untrusted data",
            [
                "indirect prompt injection web retrieval agent",
                "LLM instruction hierarchy untrusted tool output",
                "least privilege agent tool permissions prompt injection",
                "sanitize retrieved content prompt injection defenses",
            ],
        ),
        (
            "Conversation log:\nThe final answer score improved, but nobody can tell whether the planner or search tool caused the change. The user also wants reproducible regression tests.\n\nWrite an archive card defining a layered agent evaluation harness with deterministic settings and trajectory metrics.",
            "separate planning tool and answer metrics",
            [
                "agent evaluation harness planner tool trajectory final answer",
                "LLM deterministic regression tests decoding settings",
                "tool call accuracy trajectory evaluation metrics",
                "agent evaluation error attribution components",
            ],
        ),
        (
            "Conversation log:\nA model returns valid JSON that passes parsing but requests an impossible date range and an unauthorized action. The user assumed JSON mode guaranteed correctness.\n\nBuild a card distinguishing syntactic, schema, semantic, and authorization validation.",
            "valid JSON is insufficient",
            [
                "structured model output syntax schema semantic validation",
                "JSON schema does not enforce business rules",
                "LLM tool call authorization validation boundary",
                "invalid structured output repair retry policy",
            ],
        ),
        (
            "Conversation log:\nA single agent prompt plans, acts, and summarizes, making failures impossible to localize. The user is deciding whether to split it into components.\n\nCreate a knowledge card comparing a monolithic loop with planner-executor separation, including observability and latency trade-offs.",
            "separation improves control but adds latency",
            [
                "planner executor agent architecture tradeoffs",
                "monolithic agent loop versus plan execute",
                "agent observability separate planning execution",
                "multi agent orchestration latency overhead",
            ],
        ),
        (
            "Conversation log:\nAn intermittent production failure spans two model calls and three tools, but the logs have no shared identifier. The team only records the final error.\n\nWrite an archive card specifying traces, correlation IDs, redaction, and replay data for agent debugging.",
            "correlate traces and redact sensitive content",
            [
                "LLM agent distributed tracing correlation id tool calls",
                "AI observability prompt tool latency error events",
                "trace data sensitive information redaction",
                "agent replay debugging deterministic inputs",
            ],
        ),
    ],
    "knowledge_management": [
        (
            "Conversation log:\nThe user's vault has hundreds of tiny notes and thousands of links, but important ideas are still hard to find. They asked whether atomic notes automatically create useful structure.\n\nBuild a card connecting atomic notes, meaningful links, maps of content, and graph noise.",
            "meaningful links and curated maps",
            [
                "atomic notes meaningful links context limitations",
                "Obsidian map of content curated navigation",
                "knowledge graph link density noise",
                "personal knowledge management note discoverability",
            ],
        ),
        (
            "Conversation log:\nA template creates status and source fields, but inconsistent values make Dataview results unreliable. The user wants metadata without duplicating prose.\n\nCreate an archive card linking templates, typed frontmatter, controlled values, and Dataview queries.",
            "consistent typed frontmatter",
            [
                "Obsidian typed properties frontmatter schema",
                "Obsidian templates consistent metadata values",
                "Dataview query frontmatter properties",
                "knowledge base controlled vocabulary metadata",
            ],
        ),
        (
            "Conversation log:\nThe user sees backlinks and unlinked mentions for the same phrase and assumes they represent identical relationships. They want to decide which links to promote.\n\nWrite a card comparing explicit links, backlinks, and unlinked mentions, with a review workflow.",
            "unlinked mentions require contextual review",
            [
                "Obsidian backlinks unlinked mentions difference",
                "explicit internal links backlink relationship",
                "review unlinked mentions knowledge management workflow",
                "semantic relationship versus textual mention",
            ],
        ),
        (
            "Conversation log:\nTwo devices synchronized conflicting edits and an older deletion propagated everywhere. The user believed sync was also a backup.\n\nBuild a knowledge card distinguishing sync, conflict resolution, version history, and backup.",
            "sync is not backup",
            [
                "file synchronization versus backup version history",
                "Obsidian sync conflict resolution deleted files",
                "3-2-1 backup markdown vault",
                "version control notes conflict recovery",
            ],
        ),
        (
            "Conversation log:\nA saved web claim has a URL but no author, retrieval date, quotation context, or indication of which sentence it supports. The page later changed.\n\nCreate a card defining source provenance and claim-level citation metadata for an archive.",
            "source provenance enables verification",
            [
                "claim level provenance citation metadata knowledge base",
                "web citation author URL access date quotation context",
                "source changed archived evidence provenance",
                "personal knowledge management verifiable claims",
            ],
        ),
        (
            "Conversation log:\nThe user captures everything in daily notes but rarely revisits it. Permanent notes therefore lack the original decision context.\n\nWrite an archive card describing a review pipeline from daily capture to sourced permanent notes and maps of content.",
            "distill daily notes into durable knowledge",
            [
                "daily notes review permanent notes workflow",
                "progressive summarization distill durable notes",
                "source verification permanent note provenance",
                "map of content integrate permanent notes",
            ],
        ),
    ],
    "browser_automation": [
        (
            "Conversation log:\nA Manifest V3 extension stores a job queue in a service-worker variable. Jobs disappear after idle periods, and retries sometimes duplicate submissions.\n\nBuild a card connecting service-worker lifecycle, durable storage, alarms, and idempotent jobs.",
            "persist state outside the service worker",
            [
                "Manifest V3 service worker termination global variables lost",
                "Chrome extension durable job queue chrome storage",
                "chrome alarms wake service worker limitations",
                "idempotent background jobs extension retries",
            ],
        ),
        (
            "Conversation log:\nA content script can read the DOM but cannot access a page framework variable, while the service worker cannot access the DOM at all.\n\nCreate a card linking isolated worlds, main-world injection, message passing, and security boundaries.",
            "main world code requires explicit messaging",
            [
                "Chrome content script isolated world page variables",
                "chrome scripting execution world MAIN security",
                "content script service worker message passing",
                "Manifest V3 DOM access context boundaries",
            ],
        ),
        (
            "Conversation log:\nAn extension requests access to every site at install time even though automation runs on one user-selected domain. Reviewers flagged the permission scope.\n\nWrite a knowledge card connecting host permissions, activeTab, optional permissions, and least privilege.",
            "prefer activeTab or optional permissions",
            [
                "Chrome extension activeTab versus host permissions",
                "optional host permissions Manifest V3 request",
                "Chrome Web Store least privilege permission warnings",
                "extension user selected site access",
            ],
        ),
        (
            "Conversation log:\nA developer downloads automation code from a server and evaluates it inside an extension page. It works locally but violates store policy and CSP.\n\nBuild a card relating Manifest V3 CSP, remotely hosted code, bundled logic, and data-driven configuration.",
            "package executable extension logic locally",
            [
                "Manifest V3 remotely hosted code policy executable logic",
                "Chrome extension CSP eval remote scripts prohibited",
                "remote configuration data versus remote code extension",
                "Chrome Web Store Manifest V3 code review requirements",
            ],
        ),
        (
            "Conversation log:\nA browser automation script sleeps for two seconds after navigation and selects elements by generated class names. It fails under slow networks and minor redesigns.\n\nCreate a card linking explicit waits, web-first assertions, resilient locators, and SPA navigation.",
            "wait for observable states",
            [
                "browser automation explicit waits fixed sleep flaky",
                "Playwright web first assertions auto waiting",
                "resilient locators role label test id",
                "single page application navigation wait conditions",
            ],
        ),
        (
            "Conversation log:\nA service worker needs clipboard and DOM parsing capabilities, so the developer keeps a hidden tab open indefinitely. They heard about offscreen documents.\n\nWrite an archive card comparing offscreen documents, hidden tabs, supported reasons, and lifecycle cleanup.",
            "close the offscreen document when complete",
            [
                "Chrome offscreen documents supported reasons clipboard DOM parsing",
                "Manifest V3 offscreen document versus hidden tab",
                "offscreen document lifecycle create close extension",
                "service worker DOM unavailable Chrome extension",
            ],
        ),
    ],
    "openai_rag": [
        (
            "Conversation log:\nA RAG system uses very large chunks, retrieves one broad section, and then cites it for several unsupported details. The user wants better precision without losing context.\n\nBuild a card connecting semantic chunking, overlap, retrieval precision, and claim-level grounding.",
            "semantic chunking supports grounded claims",
            [
                "semantic chunking overlap RAG retrieval precision",
                "chunk size context completeness versus precision",
                "claim level grounding citations retrieved passages",
                "evaluate chunk strategy retrieval recall faithfulness",
            ],
        ),
        (
            "Conversation log:\nDense retrieval finds conceptually related documents but misses exact product codes. BM25 finds the codes but ranks irrelevant pages highly.\n\nCreate a knowledge card explaining hybrid retrieval, score fusion, and reranking.",
            "hybrid retrieval followed by reranking",
            [
                "hybrid retrieval BM25 dense exact identifier",
                "reciprocal rank fusion lexical vector search",
                "cross encoder reranking hybrid candidates",
                "RAG retrieval recall versus ranking precision",
            ],
        ),
        (
            "Conversation log:\nA vector index changed from normalized embeddings to raw vectors, but the similarity metric stayed the same. Results also cross tenant boundaries.\n\nWrite a card linking vector normalization, cosine or dot-product choice, and metadata access filters.",
            "metadata filters enforce tenant boundaries",
            [
                "normalized embeddings cosine dot product equivalence",
                "vector index metric embedding model configuration",
                "multi tenant vector search metadata access filter",
                "RAG retrieval authorization tenant isolation",
            ],
        ),
        (
            "Conversation log:\nAnswer accuracy is high on easy questions, but retrieved passages often do not support the claims. The team reports only one aggregate score.\n\nBuild a card defining retrieval relevance, groundedness, citation correctness, and answer correctness as separate metrics.",
            "evaluate retrieval grounding citations and answers",
            [
                "RAG evaluation retrieval relevance groundedness answer correctness",
                "citation correctness claim support metric",
                "evaluate retriever and generator separately",
                "RAG failure taxonomy retrieval generation attribution",
            ],
        ),
        (
            "Conversation log:\nAn API client retries every timeout immediately. Some requests are duplicated, and bursts of 429 responses make the backlog worse.\n\nCreate an archive card connecting rate limits, exponential backoff, jitter, idempotency, and Retry-After.",
            "bounded retries with jitter and idempotency",
            [
                "HTTP 429 Retry-After exponential backoff jitter",
                "API idempotency key timeout duplicate request",
                "bounded retry budget rate limiting client",
                "token request rate limit queue backpressure",
            ],
        ),
        (
            "Conversation log:\nThe team replaced an embedding model without rebuilding the index. Query vectors now have a different dimension and semantic space, yet old chunks remain searchable.\n\nWrite a card describing a safe embedding-model migration with versioned indexes, re-embedding, and evaluation.",
            "versioned reindex after embedding changes",
            [
                "embedding model migration reindex vector database",
                "embedding vectors different models incompatible spaces",
                "versioned vector index dual write migration",
                "evaluate retrieval before embedding model cutover",
            ],
        ),
    ],
}


QUERY_TEMPLATES = [
    (
        "Conversation log:\n"
        "The user asked {context}. Then they wanted a durable explanation rather than a one-line answer.\n\n"
        "Build an archive-ready knowledge card about {title}, explaining {focus}."
    ),
    (
        "Conversation excerpt:\n"
        "A project discussion raised this question: {context}. The user wants to preserve the reasoning and supporting concepts.\n\n"
        "Create an archive-ready card titled '{title}' that clarifies {focus}."
    ),
    (
        "Notes from a technical conversation:\n"
        "The unresolved point was {context}. The next step is to turn the discussion into reusable reference material.\n\n"
        "Write a structured knowledge-card request for {title}, covering {focus} and the practical takeaway."
    ),
]


def build_train_records() -> tuple[list[dict], list[dict], Counter]:
    qa_records: list[dict] = []
    plan_records: list[dict] = []
    domain_counts: Counter = Counter()

    for domain, topics in DOMAIN_TOPICS.items():
        for title, context, focus, answer, searches in topics:
            for template in QUERY_TEMPLATES:
                index = len(qa_records) + 1
                query = template.format(
                    title=title,
                    context=context,
                    focus=focus,
                )
                qa_records.append(
                    {
                        "id": f"qa_train_{index:03d}",
                        "query": query,
                        "answer": answer,
                    }
                )
                plan_records.append(
                    {
                        "id": f"plan_{index:03d}",
                        "query": query,
                        "plan": list(searches),
                    }
                )
                domain_counts[domain] += 1

    return qa_records, plan_records, domain_counts


def build_test_records() -> tuple[list[dict], Counter]:
    records: list[dict] = []
    domain_counts: Counter = Counter()

    for domain, specs in TEST_SPECS.items():
        for query, answer, _searches in specs:
            index = len(records) + 1
            records.append(
                {
                    "id": f"qa_test_{index:03d}",
                    "query": query,
                    "answer": answer,
                }
            )
            domain_counts[domain] += 1

    return records, domain_counts


def validate_records(
    qa_train: list[dict],
    qa_test: list[dict],
    planning: list[dict],
    train_domain_counts: Counter,
    test_domain_counts: Counter,
) -> None:
    if len(qa_train) != 150:
        raise ValueError(f"Expected 150 QA train samples, got {len(qa_train)}")
    if len(qa_test) != 30:
        raise ValueError(f"Expected 30 QA test samples, got {len(qa_test)}")
    if len(planning) != 150:
        raise ValueError(f"Expected 150 planning samples, got {len(planning)}")

    expected_train_domains = {domain: 30 for domain in DOMAIN_TOPICS}
    expected_test_domains = {domain: 6 for domain in TEST_SPECS}
    if dict(train_domain_counts) != expected_train_domains:
        raise ValueError(f"Unexpected train domain balance: {train_domain_counts}")
    if dict(test_domain_counts) != expected_test_domains:
        raise ValueError(f"Unexpected test domain balance: {test_domain_counts}")

    all_ids = [item["id"] for item in qa_train + qa_test + planning]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("IDs must be globally unique")

    train_queries = {item["query"].strip() for item in qa_train}
    test_queries = {item["query"].strip() for item in qa_test}
    plan_queries = {item["query"].strip() for item in planning}
    if len(train_queries) != len(qa_train):
        raise ValueError("QA train queries must be unique")
    if len(test_queries) != len(qa_test):
        raise ValueError("QA test queries must be unique")
    if train_queries & test_queries:
        raise ValueError("QA train/test query leakage detected")
    if plan_queries != train_queries:
        raise ValueError("Planning queries must match QA train queries one-to-one")
    if plan_queries & test_queries:
        raise ValueError("Planning/test query leakage detected")

    for item in qa_train + qa_test:
        if set(item) != {"id", "query", "answer"}:
            raise ValueError(f"Invalid QA schema for {item.get('id')}")
        if not all(isinstance(item[key], str) and item[key].strip() for key in item):
            raise ValueError(f"QA values must be non-empty strings for {item['id']}")

    for item in planning:
        if set(item) != {"id", "query", "plan"}:
            raise ValueError(f"Invalid planning schema for {item.get('id')}")
        if not isinstance(item["plan"], list) or not 3 <= len(item["plan"]) <= 5:
            raise ValueError(f"Plan must contain 3-5 searches for {item['id']}")
        for step in item["plan"]:
            if not isinstance(step, str) or not step.strip():
                raise ValueError(f"Plan steps must be non-empty strings for {item['id']}")
            if "web_search(" in step:
                raise ValueError(f"Store raw search text without wrappers for {item['id']}")


def write_json(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root that contains the data directory",
    )
    args = parser.parse_args()

    qa_train, planning, train_domain_counts = build_train_records()
    qa_test, test_domain_counts = build_test_records()
    validate_records(
        qa_train,
        qa_test,
        planning,
        train_domain_counts,
        test_domain_counts,
    )

    write_json(args.output_root / "data/qa_data/train.json", qa_train)
    write_json(args.output_root / "data/qa_data/test.json", qa_test)
    write_json(args.output_root / "data/planning_data/train.json", planning)

    print("Generated and validated:")
    print(f"  QA train: {len(qa_train)}")
    print(f"  QA test: {len(qa_test)}")
    print(f"  Planning train: {len(planning)}")


if __name__ == "__main__":
    main()
