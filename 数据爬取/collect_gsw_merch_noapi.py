# -*- coding: utf-8 -*-
"""
collect_gsw_merch_stable_noapi.py

稳定抓取（无API Key）勇士周边相关数据的三类来源：
1) NBA Communications (pr.nba.com) 与 Team Merchandise / Jersey Sales 相关的新闻稿列表与正文
2) Wikimedia Pageviews API：Golden State Warriors / Stephen Curry 等页面三年日访问量
3) eBay 已售出（Sold/Completed）列表抽样：球衣/帽衫/帽子/纪念品关键词的成交价与数量 proxy

默认不抓 Google Trends（pytrends 容易 429），可通过 --enable_pytrends 选择性开启，失败自动跳过。

输出：
- outdir/sources.json
- outdir/nba_pr_posts.csv
- outdir/wiki_pageviews_daily.csv
- outdir/wiki_pageviews_monthly.csv
- outdir/ebay_sold_listings.csv
- outdir/ebay_sold_summary.csv
- outdir/trends_google_optional.csv (仅开启 pytrends 且成功时)
"""

import os
import re
import json
import time
import math
import argparse
import datetime as dt
from urllib.parse import urljoin, urlencode

import requests
import pandas as pd
from bs4 import BeautifulSoup
from dateutil import parser as dateparser
from tqdm import tqdm

# -----------------------------
# HTTP utils (retry + headers)
# -----------------------------
DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/122.0.0.0 Safari/537.36"
)

def make_session(user_agent=DEFAULT_UA):
    s = requests.Session()
    s.headers.update({
        "User-Agent": user_agent,
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
        "Connection": "keep-alive",
    })
    # Optional: requests retry adapter
    try:
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        # urllib3 1.26+ uses allowed_methods; older uses method_whitelist
        try:
            retry = Retry(
                total=5,
                backoff_factor=0.6,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=frozenset(["GET", "HEAD"])
            )
        except TypeError:
            retry = Retry(
                total=5,
                backoff_factor=0.6,
                status_forcelist=(429, 500, 502, 503, 504),
                method_whitelist=frozenset(["GET", "HEAD"])
            )

        adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
    except Exception:
        # 不阻塞主流程
        pass
    return s

def safe_get(session, url, timeout=30, sleep=0.6):
    r = session.get(url, timeout=timeout)
    # 轻微限速，减少被封概率
    if sleep and sleep > 0:
        time.sleep(sleep)
    return r

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

# -----------------------------
# 1) NBA PR (NBA Communications)
# -----------------------------
NBA_PR_BASE = "https://pr.nba.com/"

def parse_pr_tag_page_for_links(html, base_url=NBA_PR_BASE):
    """
    pr.nba.com 的 tag 页面结构不太稳定，不依赖 class，
    直接从 h2/h3 的链接里抽取文章链接。
    """
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.select("h2 a, h3 a"):
        href = a.get("href", "").strip()
        if not href:
            continue
        full = urljoin(base_url, href)
        if full.startswith(base_url) and "/tag/" not in full:
            links.append(full)
    # 去重保序
    seen = set()
    uniq = []
    for x in links:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq

def parse_pr_post(html, url):
    soup = BeautifulSoup(html, "lxml")
    title = None
    # 常见：h1.entry-title 或 h1
    h1 = soup.find("h1")
    if h1:
        title = h1.get_text(" ", strip=True)

    # 尝试抓发布日期（time 或 meta）
    published = None
    t = soup.find("time")
    if t and t.get("datetime"):
        try:
            published = dateparser.parse(t["datetime"]).date().isoformat()
        except Exception:
            pass
    if not published:
        meta = soup.find("meta", attrs={"property": "article:published_time"})
        if meta and meta.get("content"):
            try:
                published = dateparser.parse(meta["content"]).date().isoformat()
            except Exception:
                pass

    # 正文
    article = soup.find("article")
    if article:
        text = article.get_text("\n", strip=True)
    else:
        # fallback
        text = soup.get_text("\n", strip=True)

    snippet = re.sub(r"\s+", " ", text)[:500]
    return {
        "url": url,
        "title": title or "",
        "published_date": published or "",
        "snippet_500": snippet,
    }

def collect_nba_pr_posts(session, outdir, max_pages=5, timeout=30):
    """
    以 Team Merchandise tag 为入口抓文章列表与正文。
    """
    tag_url = urljoin(NBA_PR_BASE, "tag/team-merchandise/")
    all_links = []

    for p in range(1, max_pages + 1):
        page_url = tag_url if p == 1 else urljoin(tag_url, f"page/{p}/")
        r = safe_get(session, page_url, timeout=timeout, sleep=0.8)
        if r.status_code != 200:
            break
        links = parse_pr_tag_page_for_links(r.text, base_url=NBA_PR_BASE)
        if not links:
            break
        # 若后续页与前一页完全重复，停止
        new_cnt = 0
        for lk in links:
            if lk not in all_links:
                all_links.append(lk)
                new_cnt += 1
        if new_cnt == 0:
            break

    rows = []
    for lk in tqdm(all_links, desc="NBA PR posts", unit="post"):
        r = safe_get(session, lk, timeout=timeout, sleep=0.8)
        if r.status_code != 200:
            continue
        rows.append(parse_pr_post(r.text, lk))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "nba_pr_posts.csv"), index=False, encoding="utf-8-sig")
    return df, {"tag_url": tag_url, "posts_collected": int(len(df))}

# -----------------------------
# 2) Wikimedia Pageviews API
# -----------------------------
WIKI_API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"

def wiki_pageviews(session, project, article, start_yyyymmdd, end_yyyymmdd, access="all-access", agent="all-agents", granularity="daily", timeout=30):
    """
    Wikimedia Pageviews API
    official docs: https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html
    """
    # API 要求 article URL-encoded（空格->%20 等）
    from urllib.parse import quote
    article_enc = quote(article, safe="")
    url = f"{WIKI_API}{project}/{access}/{agent}/{article_enc}/{granularity}/{start_yyyymmdd}00/{end_yyyymmdd}00"
    r = safe_get(session, url, timeout=timeout, sleep=0.4)
    if r.status_code != 200:
        return None, {"status": r.status_code, "url": url}
    data = r.json()
    items = data.get("items", [])
    rows = []
    for it in items:
        ts = it.get("timestamp", "")
        # ts like 2025010100
        day = dt.datetime.strptime(ts[:8], "%Y%m%d").date().isoformat()
        rows.append({
            "date": day,
            "project": project,
            "article": article,
            "views": int(it.get("views", 0)),
            "access": access,
            "agent": agent,
            "granularity": granularity,
        })
    return pd.DataFrame(rows), {"status": 200, "url": url}

def collect_wiki_pageviews(session, outdir, years=3, timeout=30):
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * years)
    start_s = start.strftime("%Y%m%d")
    end_s = end.strftime("%Y%m%d")

    # 你可按需扩展（核心：球队 + 核心球星）
    targets = [
        ("en.wikipedia", "Golden_State_Warriors"),
        ("en.wikipedia", "Stephen_Curry"),
        ("en.wikipedia", "Chase_Center"),
        ("en.wikipedia", "Draymond_Green"),
        ("en.wikipedia", "Klay_Thompson"),
    ]

    all_df = []
    meta = {"timeframe": {"start": start.isoformat(), "end": end.isoformat()}, "targets": []}

    for project, article in tqdm(targets, desc="Wiki pageviews", unit="page"):
        df, info = wiki_pageviews(session, project, article, start_s, end_s, timeout=timeout)
        meta["targets"].append({"project": project, "article": article, **info})
        if df is not None and len(df) > 0:
            all_df.append(df)

    daily = pd.concat(all_df, ignore_index=True) if all_df else pd.DataFrame(columns=["date","project","article","views"])
    daily_path = os.path.join(outdir, "wiki_pageviews_daily.csv")
    daily.to_csv(daily_path, index=False, encoding="utf-8-sig")

    # monthly aggregate
    if len(daily) > 0:
        daily["date"] = pd.to_datetime(daily["date"])
        daily["month"] = daily["date"].dt.to_period("M").astype(str)
        monthly = daily.groupby(["month", "project", "article"], as_index=False)["views"].sum()
    else:
        monthly = pd.DataFrame(columns=["month","project","article","views"])

    monthly_path = os.path.join(outdir, "wiki_pageviews_monthly.csv")
    monthly.to_csv(monthly_path, index=False, encoding="utf-8-sig")
    return daily, monthly, meta

# -----------------------------
# 3) eBay sold listings (no API)
# -----------------------------
def ebay_sold_search_url(query, page=1, site="www.ebay.com"):
    # 已售出+已完成：LH_Sold=1&LH_Complete=1
    # _pgn: 页码
    params = {
        "_nkw": query,
        "LH_Sold": "1",
        "LH_Complete": "1",
        "_pgn": str(page),
    }
    return f"https://{site}/sch/i.html?{urlencode(params)}"

_price_re = re.compile(r"[\$£€]\s*([0-9][0-9,]*\.?[0-9]*)")

def parse_ebay_price(s):
    if not s:
        return None, None
    m = _price_re.search(s)
    if not m:
        return None, None
    raw = m.group(0).strip()
    val = float(m.group(1).replace(",", ""))
    cur = raw[0]
    return val, cur

def collect_ebay_sold(session, outdir, pages=3, timeout=30, site="www.ebay.com"):
    keywords = [
        "Golden State Warriors jersey",
        "Stephen Curry jersey",
        "Golden State Warriors hoodie",
        "Golden State Warriors hat",
        "Golden State Warriors memorabilia",
        "Golden State Warriors souvenir",
    ]

    rows = []
    run_date = dt.date.today().isoformat()

    for kw in keywords:
        for p in range(1, pages + 1):
            url = ebay_sold_search_url(kw, page=p, site=site)
            r = safe_get(session, url, timeout=timeout, sleep=1.0)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "lxml")
            items = soup.select("li.s-item")
            if not items:
                break

            for it in items:
                title_el = it.select_one(".s-item__title")
                link_el = it.select_one("a.s-item__link")
                price_el = it.select_one(".s-item__price")
                ship_el = it.select_one(".s-item__shipping, .s-item__logisticsCost")
                sold_el = it.select_one(".s-item__caption-section .POSITIVE")  # 结构可能变，留空也无妨

                title = title_el.get_text(" ", strip=True) if title_el else ""
                href = link_el.get("href", "") if link_el else ""
                price_txt = price_el.get_text(" ", strip=True) if price_el else ""
                ship_txt = ship_el.get_text(" ", strip=True) if ship_el else ""
                sold_txt = sold_el.get_text(" ", strip=True) if sold_el else ""

                price_val, currency = parse_ebay_price(price_txt)
                ship_val, ship_cur = parse_ebay_price(ship_txt)

                # 过滤“Shop on eBay”之类的空标题
                if not title or title.lower() in ("shop on ebay",):
                    continue

                rows.append({
                    "run_date": run_date,
                    "keyword": kw,
                    "page": p,
                    "title": title,
                    "price_text": price_txt,
                    "price_value": price_val,
                    "currency": currency,
                    "shipping_text": ship_txt,
                    "shipping_value": ship_val,
                    "url": href,
                    "sold_text": sold_txt,
                    "source_url": url,
                })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "ebay_sold_listings.csv"), index=False, encoding="utf-8-sig")

    # 汇总：按关键词给出样本量、均价、中位数
    if len(df) > 0 and "price_value" in df.columns:
        g = df.dropna(subset=["price_value"]).groupby("keyword")
        summary = g["price_value"].agg(["count", "mean", "median", "min", "max"]).reset_index()
        summary.rename(columns={
            "count": "n",
            "mean": "price_mean",
            "median": "price_median",
            "min": "price_min",
            "max": "price_max",
        }, inplace=True)
    else:
        summary = pd.DataFrame(columns=["keyword","n","price_mean","price_median","price_min","price_max"])

    summary.to_csv(os.path.join(outdir, "ebay_sold_summary.csv"), index=False, encoding="utf-8-sig")
    return df, summary, {"keywords": keywords, "pages_each": pages, "site": site}

# -----------------------------
# 4) OPTIONAL pytrends (may 429)
# -----------------------------
def try_collect_google_trends(outdir, years=3, geo="US"):
    """
    可选：启用 pytrends。Google 429 很常见，失败就返回空表。
    """
    try:
        from pytrends.request import TrendReq
        end = dt.date.today()
        start = end - dt.timedelta(days=365 * years)
        timeframe = f"{start.isoformat()} {end.isoformat()}"

        terms = [
            "Golden State Warriors jersey",
            "Stephen Curry jersey",
            "Golden State Warriors hoodie",
            "Golden State Warriors hat",
            "Golden State Warriors memorabilia",
        ]

        pytrends = TrendReq(hl="en-US", tz=0, retries=2, backoff_factor=0.4)
        pytrends.build_payload(terms, timeframe=timeframe, geo=geo, gprop="")

        iot = pytrends.interest_over_time()
        if iot is None or len(iot) == 0:
            df = pd.DataFrame()
        else:
            df = iot.reset_index()
        df.to_csv(os.path.join(outdir, "trends_google_optional.csv"), index=False, encoding="utf-8-sig")
        return df, {"status": "ok", "timeframe": timeframe, "geo": geo, "terms": terms}
    except Exception as e:
        # 429 / sorry / 其他错误：直接跳过，保证主流程稳定
        df = pd.DataFrame()
        df.to_csv(os.path.join(outdir, "trends_google_optional.csv"), index=False, encoding="utf-8-sig")
        return df, {"status": "skipped", "reason": repr(e)}

# -----------------------------
# main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=str, default="out_gsw_merch_stable_noapi")
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--ebay_pages", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--enable_pytrends", action="store_true", help="可选：启用 Google Trends（容易 429，失败自动跳过）")
    ap.add_argument("--geo", type=str, default="US")
    args = ap.parse_args()

    outdir = ensure_dir(args.outdir)
    session = make_session()

    sources = {
        "run_utc": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "outdir": os.path.abspath(outdir),
        "components": {}
    }

    # NBA PR
    pr_df, pr_meta = collect_nba_pr_posts(session, outdir, max_pages=5, timeout=args.timeout)
    sources["components"]["nba_pr_team_merchandise"] = pr_meta

    # Wiki pageviews
    daily, monthly, wiki_meta = collect_wiki_pageviews(session, outdir, years=args.years, timeout=args.timeout)
    sources["components"]["wikimedia_pageviews"] = wiki_meta

    # eBay sold
    ebay_df, ebay_sum, ebay_meta = collect_ebay_sold(session, outdir, pages=args.ebay_pages, timeout=args.timeout)
    sources["components"]["ebay_sold_completed"] = {
        "meta": ebay_meta,
        "rows": int(len(ebay_df)),
        "summary_rows": int(len(ebay_sum)),
    }

    # optional trends
    if args.enable_pytrends:
        tdf, tmeta = try_collect_google_trends(outdir, years=args.years, geo=args.geo)
        sources["components"]["google_trends_pytrends_optional"] = tmeta
    else:
        sources["components"]["google_trends_pytrends_optional"] = {
            "status": "disabled_by_default",
            "reason": "pytrends frequently hits Google bot protection (429/sorry)."
        }

    with open(os.path.join(outdir, "sources.json"), "w", encoding="utf-8") as f:
        json.dump(sources, f, ensure_ascii=False, indent=2)

    print("\n=== DONE ===")
    print(f"Outdir: {os.path.abspath(outdir)}")
    print(f"NBA PR posts: {len(pr_df)} -> nba_pr_posts.csv")
    print(f"Wiki daily rows: {len(daily)} -> wiki_pageviews_daily.csv")
    print(f"eBay sold rows: {len(ebay_df)} -> ebay_sold_listings.csv")
    if args.enable_pytrends:
        print("Google Trends: enabled (see trends_google_optional.csv; may be empty if blocked)")
    else:
        print("Google Trends: disabled by default (stable mode)")

if __name__ == "__main__":
    main()
