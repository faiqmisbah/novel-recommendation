
from pathlib import Path
import sys
import json
import html
import re

import streamlit as st
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from recommender_engine import (
    load_books,
    search_books,
    recommend_hybrid,
)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Novel Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# HELPERS
# ============================================================

def author_name(value):
    """Convert Goodreads author metadata into a clean display string."""
    if value is None:
        return "Unknown Author"

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none"}:
        return "Unknown Author"

    try:
        data = json.loads(text)

        if isinstance(data, list):
            names = []
            for item in data:
                if not isinstance(item, dict):
                    continue

                # The current dataset commonly stores author_id only.
                # Keep the identifier compact rather than displaying raw JSON.
                name = (
                    item.get("name")
                    or item.get("author")
                    or item.get("author_name")
                )

                if name:
                    names.append(str(name))

            if names:
                return ", ".join(dict.fromkeys(names))

            # If only author_id exists, show a clean identifier.
            ids = [
                str(item.get("author_id"))
                for item in data
                if isinstance(item, dict) and item.get("author_id")
            ]
            if ids:
                return "Goodreads Author"

    except Exception:
        pass

    return text[:120]


def clean_title(value):
    if value is None:
        return "Untitled"
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return "Untitled"
    return text


def book_initials(title):
    words = re.findall(r"[A-Za-zÀ-ÿ0-9]+", clean_title(title))
    if not words:
        return "📖"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def safe_score(value):
    try:
        return float(value)
    except Exception:
        return 0.0


def inject_css():
    st.markdown(
        """
        <style>
        /* ---------- Global ---------- */
        .stApp {
            background:
                radial-gradient(circle at 82% 5%, rgba(124, 58, 237, .13), transparent 27%),
                radial-gradient(circle at 15% 25%, rgba(59, 130, 246, .07), transparent 30%),
                #07101f;
        }

        [data-testid="stHeader"] {
            background: rgba(7, 16, 31, .78);
        }

        .block-container {
            max-width: 1380px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }

        h1, h2, h3 {
            letter-spacing: -.025em;
        }

        p, label, .stMarkdown {
            color: #d7dceb;
        }

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101b30 0%, #091321 100%);
            border-right: 1px solid rgba(148, 163, 184, .13);
        }

        .side-brand {
            padding: 8px 8px 18px;
        }

        .side-brand .icon {
            font-size: 2rem;
        }

        .side-brand .title {
            font-size: 1.1rem;
            font-weight: 800;
            color: #f6f3ff;
            margin-top: 5px;
        }

        .side-brand .subtitle {
            color: #8993aa;
            font-size: .78rem;
            line-height: 1.45;
        }

        .side-card {
            border: 1px solid rgba(139, 92, 246, .22);
            background: rgba(15, 23, 42, .7);
            border-radius: 14px;
            padding: 14px;
            margin-top: 18px;
        }

        .side-card-title {
            font-size: .82rem;
            color: #c4b5fd;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .alpha-value {
            color: #a855f7;
            font-size: 2rem;
            font-weight: 900;
            line-height: 1;
            margin: 7px 0 12px;
        }

        .alpha-line {
            color: #aab3c7;
            font-size: .76rem;
            margin: 4px 0;
        }

        /* ---------- Hero ---------- */
        .hero {
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(139, 92, 246, .20);
            border-radius: 24px;
            padding: 30px 34px;
            margin-bottom: 22px;
            background:
                radial-gradient(circle at 88% 18%, rgba(168, 85, 247, .33), transparent 23%),
                radial-gradient(circle at 75% 75%, rgba(76, 29, 149, .30), transparent 30%),
                linear-gradient(120deg, #0d1728 0%, #10162d 55%, #16132e 100%);
            box-shadow: 0 20px 70px rgba(0,0,0,.20);
        }

        .hero::after {
            content: "✦  ✧  ✦";
            position: absolute;
            right: 35px;
            top: 24px;
            color: rgba(196,181,253,.32);
            font-size: 1.5rem;
            letter-spacing: 14px;
        }

        .hero-kicker {
            color: #a78bfa;
            font-size: .82rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: .12em;
        }

        .hero-title {
            font-size: clamp(2.1rem, 4vw, 3.4rem);
            font-weight: 900;
            margin: 6px 0 4px;
            color: #faf8ff;
        }

        .hero-title span {
            background: linear-gradient(90deg, #f0abfc, #a78bfa, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            color: #b8c0d3;
            max-width: 720px;
            font-size: 1rem;
            line-height: 1.65;
            margin-bottom: 20px;
        }

        /* ---------- Stat cards ---------- */
        .stats {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            max-width: 760px;
        }

        .stat {
            background: rgba(8, 15, 29, .55);
            border: 1px solid rgba(148, 163, 184, .14);
            border-radius: 14px;
            padding: 13px 16px;
        }

        .stat-label {
            color: #8f9ab0;
            font-size: .72rem;
            text-transform: uppercase;
            letter-spacing: .06em;
        }

        .stat-value {
            color: #f8fafc;
            font-size: 1.45rem;
            font-weight: 900;
            margin-top: 3px;
        }

        /* ---------- Section cards ---------- */
        .section-card {
            background: linear-gradient(145deg, rgba(15, 28, 48, .82), rgba(9, 19, 34, .88));
            border: 1px solid rgba(148, 163, 184, .12);
            border-radius: 20px;
            padding: 22px;
            margin: 18px 0;
        }

        .section-head {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 15px;
        }

        .section-icon {
            width: 42px;
            height: 42px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 12px;
            background: linear-gradient(145deg, #6d28d9, #4c1d95);
            box-shadow: 0 8px 24px rgba(109,40,217,.25);
            font-size: 1.15rem;
        }

        .section-title {
            color: #f4f4f8;
            font-size: 1.35rem;
            font-weight: 850;
            margin: 0;
        }

        .section-help {
            color: #8792a9;
            font-size: .84rem;
            margin-top: 2px;
        }

        /* ---------- Search results ---------- */
        .result-item {
            display: flex;
            align-items: center;
            gap: 14px;
            border: 1px solid rgba(148,163,184,.11);
            background: rgba(15, 23, 42, .58);
            border-radius: 14px;
            padding: 11px 13px;
            margin: 8px 0;
        }

        .book-cover {
            width: 48px;
            height: 66px;
            flex: 0 0 48px;
            border-radius: 7px;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 4px;
            color: #eee7ff;
            font-size: .72rem;
            font-weight: 900;
            background: linear-gradient(145deg, #6d28d9, #312e81);
            border: 1px solid rgba(196,181,253,.25);
        }

        .book-info {
            min-width: 0;
            flex: 1;
        }

        .book-title {
            color: #f3f4f6;
            font-size: .93rem;
            font-weight: 750;
            line-height: 1.3;
        }

        .book-author {
            color: #8f9ab0;
            font-size: .77rem;
            margin-top: 3px;
        }

        /* ---------- Selected books ---------- */
        .selected-card {
            border: 1px solid rgba(168,85,247,.23);
            background: rgba(30, 20, 55, .42);
            border-radius: 14px;
            padding: 13px;
            min-height: 95px;
        }

        .selected-number {
            display: inline-flex;
            width: 28px;
            height: 28px;
            align-items: center;
            justify-content: center;
            border-radius: 8px;
            background: #4c1d95;
            color: #ede9fe;
            font-weight: 800;
            font-size: .78rem;
            margin-bottom: 8px;
        }

        /* ---------- Recommendation cards ---------- */
        .rec-card {
            display: grid;
            grid-template-columns: 42px 58px minmax(0, 1fr) 180px;
            gap: 14px;
            align-items: center;
            border: 1px solid rgba(148,163,184,.13);
            background: linear-gradient(110deg, rgba(12,25,44,.9), rgba(17,18,40,.88));
            border-radius: 16px;
            padding: 13px;
            margin: 10px 0;
            transition: transform .15s ease, border-color .15s ease;
        }

        .rec-card:hover {
            transform: translateY(-1px);
            border-color: rgba(139,92,246,.34);
        }

        .rank {
            width: 34px;
            height: 34px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 9px;
            background: linear-gradient(145deg,#6d28d9,#3b1a75);
            color: #f5f3ff;
            font-weight: 900;
        }

        .rec-cover {
            width: 58px;
            height: 78px;
            border-radius: 8px;
        }

        .rec-title {
            color: #f8fafc;
            font-size: .98rem;
            font-weight: 800;
            line-height: 1.35;
        }

        .rec-author {
            color: #8f9ab0;
            font-size: .76rem;
            margin-top: 4px;
        }

        .score-box {
            text-align: right;
        }

        .score-label {
            color: #909bb0;
            font-size: .72rem;
        }

        .score {
            color: #b36cff;
            font-size: 1.35rem;
            font-weight: 900;
            line-height: 1.15;
        }

        .score-detail {
            color: #9ca6bb;
            font-size: .7rem;
            line-height: 1.45;
            margin-top: 3px;
        }

        /* ---------- Buttons ---------- */
        div.stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(139,92,246,.35);
            background: linear-gradient(145deg, #6d28d9, #4c1d95);
            color: white;
            font-weight: 750;
            min-height: 40px;
        }

        div.stButton > button:hover {
            border-color: #a78bfa;
            color: white;
        }

        /* Search input */
        div[data-baseweb="input"] {
            border-radius: 11px;
        }

        /* Selectbox */
        div[data-baseweb="select"] > div {
            border-radius: 11px;
            background: #10192a;
        }

        /* Alert */
        .success-box {
            border: 1px solid rgba(34,197,94,.35);
            background: rgba(6,78,59,.28);
            color: #86efac;
            border-radius: 13px;
            padding: 13px 15px;
            margin: 12px 0 16px;
            font-weight: 700;
        }

        .hint-box {
            border: 1px solid rgba(139,92,246,.18);
            background: rgba(76,29,149,.12);
            color: #c4b5fd;
            border-radius: 12px;
            padding: 12px 14px;
            font-size: .82rem;
            margin: 10px 0;
        }

        .footer {
            text-align: center;
            color: #657087;
            font-size: .72rem;
            margin-top: 38px;
        }

        @media (max-width: 900px) {
            .stats {
                grid-template-columns: 1fr;
            }

            .rec-card {
                grid-template-columns: 38px 50px minmax(0, 1fr);
            }

            .score-box {
                grid-column: 3;
                text-align: left;
            }

            .rec-cover {
                width: 50px;
                height: 68px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(icon, title, help_text):
    st.markdown(
        f"""
        <div class="section-head">
            <div class="section-icon">{icon}</div>
            <div>
                <div class="section-title">{title}</div>
                <div class="section-help">{help_text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_book_result(row):
    title = html.escape(clean_title(row.get("title")))
    author = html.escape(author_name(row.get("author", "")))
    initials = html.escape(book_initials(row.get("title")))

    return f"""
    <div class="result-item">
        <div class="book-cover">{initials}</div>
        <div class="book-info">
            <div class="book-title">{title}</div>
            <div class="book-author">{author}</div>
        </div>
    </div>
    """


def render_selected_book(row, number):
    title = html.escape(clean_title(row.get("title")))
    author = html.escape(author_name(row.get("author", "")))

    st.markdown(
        f"""
        <div class="selected-card">
            <div class="selected-number">{number}</div>
            <div class="book-title">{title}</div>
            <div class="book-author">{author}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation(row, rank):
    title = html.escape(clean_title(row.get("title")))
    author = html.escape(author_name(row.get("author", "")))
    initials = html.escape(book_initials(row.get("title")))

    hybrid = safe_score(row.get("hybrid_score"))
    cf = safe_score(row.get("cf_score"))
    content = safe_score(row.get("content_score"))

    st.markdown(
        f"""
        <div class="rec-card">
            <div class="rank">{rank}</div>
            <div class="book-cover rec-cover">{initials}</div>
            <div>
                <div class="rec-title">{title}</div>
                <div class="rec-author">Author: {author}</div>
            </div>
            <div class="score-box">
                <div class="score-label">Hybrid Score</div>
                <div class="score">{hybrid:.4f}</div>
                <div class="score-detail">
                    Collaborative: {cf:.4f}<br>
                    Content: {content:.4f}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# APP STATE
# ============================================================

inject_css()

if "selected_books" not in st.session_state:
    st.session_state.selected_books = []

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
            <div class="icon">📖</div>
            <div class="title">Novel Recommender</div>
            <div class="subtitle">
                Hybrid recommendation system<br>
                Fantasy & Paranormal
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🧭 Navigation")
    st.markdown(
        """
        <div style="color:#aeb7c9;line-height:2.2;font-size:.9rem;">
        🏠 Home<br>
        🔎 Find a Novel<br>
        ❤️ My Selection<br>
        ✨ Recommendations<br>
        ℹ️ About
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="side-card">
            <div class="side-card-title">Hybrid Model</div>
            <div style="color:#aeb7c9;font-size:.76rem;">α (Alpha)</div>
            <div class="alpha-value">0.90</div>
            <div class="alpha-line">● 90% Collaborative</div>
            <div class="alpha-line">● 10% Content-Based</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# HERO
# ============================================================

books = load_books()

st.markdown(
    f"""
    <div class="hero">
        <div class="hero-kicker">Fantasy · Paranormal · Hybrid AI</div>
        <div class="hero-title">📚 Novel <span>Recommender</span></div>
        <div class="hero-subtitle">
            Discover novels you might love based on your selected favorites.
            The system combines reader interaction patterns with content
            similarity to deliver Top-10 recommendations.
        </div>
        <div class="stats">
            <div class="stat">
                <div class="stat-label">Total Books</div>
                <div class="stat-value">{len(books):,}</div>
            </div>
            <div class="stat">
                <div class="stat-label">Total Users</div>
                <div class="stat-value">49,980</div>
            </div>
            <div class="stat">
                <div class="stat-label">Interactions</div>
                <div class="stat-value">3,070,371</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 1. SEARCH
# ============================================================

st.markdown('<div class="section-card">', unsafe_allow_html=True)
render_section_header(
    "🔎",
    "1. Find a Novel",
    "Enter a novel title to use as your preference.",
)

query = st.text_input(
    "Enter a novel title",
    placeholder="e.g. Harry Potter",
    label_visibility="collapsed",
)

if query.strip():
    results = search_books(query, limit=12)

    if results.empty:
        st.warning("No novels found. Try another keyword.")
    else:
        st.caption(
            f"Found {len(results)} results. "
            "Select a novel to add it to your selection."
        )

        for idx, (_, row) in enumerate(results.iterrows()):
            cols = st.columns([0.12, 0.68, 0.20])

            with cols[0]:
                st.markdown(
                    f"""
                    <div class="book-cover">
                        {html.escape(book_initials(row.get("title")))}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with cols[1]:
                st.markdown(
                    f"**{clean_title(row.get('title'))}**"
                )
                st.caption(
                    author_name(row.get("author", ""))
                )

            with cols[2]:
                book_id = str(row["book_id"])
                already = book_id in st.session_state.selected_books

                if already:
                    st.button(
                        "✓ Selected",
                        key=f"already_{book_id}",
                        disabled=True,
                    )
                else:
                    if st.button(
                        "＋ Add",
                        key=f"add_{book_id}",
                    ):
                        if len(st.session_state.selected_books) >= 5:
                            st.warning(
                                "Maximum 5 novels. Remove one of your selections first."
                            )
                        else:
                            st.session_state.selected_books.append(book_id)
                            st.session_state.recommendations = None
                            st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# 2. SELECTED BOOKS
# ============================================================

st.markdown('<div class="section-card">', unsafe_allow_html=True)

selected_count = len(st.session_state.selected_books)

left, right = st.columns([4, 1])

with left:
    render_section_header(
        "❤️",
        "2. Your Selected Novels",
        "Select between 1 and 5 novels as your preference.",
    )

with right:
    st.metric(
        "Selected",
        f"{selected_count} / 5"
    )

if selected_count == 0:
    st.markdown(
        """
        <div class="hint-box">
            💡 No novels selected yet. Use the search box above
            to add your favorite novels.
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    selected_df = books[
        books["book_id"].astype(str).isin(
            st.session_state.selected_books
        )
    ].copy()

    # Preserve selection order.
    order = {
        book_id: i
        for i, book_id in enumerate(
            st.session_state.selected_books
        )
    }
    selected_df["_order"] = (
        selected_df["book_id"]
        .astype(str)
        .map(order)
    )
    selected_df = selected_df.sort_values("_order")

    cols = st.columns(min(5, max(1, len(selected_df))))

    for idx, (_, row) in enumerate(selected_df.iterrows()):
        with cols[idx]:
            render_selected_book(row, idx + 1)

            if st.button(
                "Remove",
                key=f"remove_{row['book_id']}",
            ):
                st.session_state.selected_books.remove(
                    str(row["book_id"])
                )
                st.session_state.recommendations = None
                st.rerun()

    if st.button(
        "🗑 Clear All Selections",
        key="clear_all",
    ):
        st.session_state.selected_books = []
        st.session_state.recommendations = None
        st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# 3. RECOMMENDATION
# ============================================================

st.markdown('<div class="section-card">', unsafe_allow_html=True)

render_section_header(
    "✨",
    "3. Get Recommendations",
    "The system will display the top 10 novels with the highest hybrid scores.",
)

col_a, col_b = st.columns([3, 1])

with col_a:
    st.markdown(
        """
        <div style="color:#aeb7c9;font-size:.86rem;padding-top:8px;">
        Final model uses α = 0.90:
        <b>90% Collaborative Filtering</b> + <b>10% Content-Based Filtering</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_b:
    get_rec = st.button(
        "✨ Get Recommendations",
        type="primary",
        use_container_width=True,
        disabled=(selected_count == 0),
    )

if get_rec:
    with st.spinner(
        "Calculating the best recommendations for you..."
    ):
        st.session_state.recommendations = recommend_hybrid(
            st.session_state.selected_books,
            n_recommendations=10,
            alpha=0.90,
        )

if st.session_state.recommendations is not None:
    recommendations = st.session_state.recommendations

    if recommendations.empty:
        st.warning(
            "No recommendations could be generated yet."
        )
    else:
        st.markdown(
            f"""
            <div class="success-box">
                ✓ Recommendations successfully generated — here are the top 10 novels
                with the highest hybrid scores.
            </div>
            """,
            unsafe_allow_html=True,
        )

        for rank, (_, row) in enumerate(
            recommendations.iterrows(),
            start=1,
        ):
            render_recommendation(row, rank)

st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# ABOUT / FOOTER
# ============================================================

with st.expander("ℹ️ About the System"):
    st.markdown(
        """
        **Novel Recommender** is a prototype recommendation system
        for **Fantasy & Paranormal** novels.

        **Core Methods**
        - Collaborative Filtering based on user interaction patterns.
        - Content-Based Filtering based on TF-IDF representation of book metadata.
        - Hybrid Recommendation with **α = 0.90**.

        **Output**
        - Top-10 recommendations.
        - Hybrid Score.
        - Collaborative Score.
        - Content-Based Score.

        This prototype uses the precomputed final dataset from research and
        does not retrain models during application usage.
        """
    )

st.markdown(
    """
    <div class="footer">
        Novel Recommender · Hybrid Fantasy & Paranormal · Prototype Research
    </div>
    """,
    unsafe_allow_html=True,
)
