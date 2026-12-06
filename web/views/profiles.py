from flask import Blueprint, abort, render_template, request

from . import one, page_args, pager, rows

bp = Blueprint("profiles", __name__, url_prefix="/profiles")
SORTS = {"images": "n_images DESC, subject_id", "cases": "n_cases DESC, subject_id", "id": "subject_id"}


@bp.get("/")
def index():
    q = (request.args.get("q") or "").strip().upper()
    sex = request.args.get("sex") or ""
    min_images = request.args.get("min_images", type=int)
    sort = request.args.get("sort") if request.args.get("sort") in SORTS else "images"
    where, p = [], {}
    if q:
        where.append("subject_id LIKE :q"); p["q"] = f"%{q}%"
    if sex in ("male", "female", "unknown"):
        where.append("sex = :sex"); p["sex"] = sex
    if min_images:
        where.append("n_images >= :mi"); p["mi"] = min_images
    w = ("WHERE " + " AND ".join(where)) if where else ""
    total = one(f"SELECT COUNT(*) AS n FROM v_subject_summary {w}", p)["n"]
    page, off, size = page_args()
    items = rows(f"""SELECT * FROM v_subject_summary {w} ORDER BY {SORTS[sort]}
                     OFFSET :off ROWS FETCH NEXT :lim ROWS ONLY""", {**p, "off": off, "lim": size})
    return render_template("profiles/index.html", items=items, pg=pager(total, page, size),
                           f={"q": q, "sex": sex, "min_images": min_images or "", "sort": sort})


@bp.get("/<subject_id>")
def detail(subject_id):
    s = one("SELECT * FROM v_subject_summary WHERE subject_id = :1", [subject_id])
    if not s:
        abort(404)
    images = rows("""SELECT image_id, lesion_id, age_approx, anatom_site, thumbnail_url, license
                       FROM v_image_library WHERE subject_id = :1 ORDER BY anatom_site, image_id""", [subject_id])
    cases = rows("SELECT * FROM v_case_overview WHERE subject_id = :1 ORDER BY case_id DESC", [subject_id])
    sites = {}
    for i in images:
        sites[i["anatom_site"]] = sites.get(i["anatom_site"], 0) + 1
    return render_template("profiles/detail.html", s=s, images=images, cases=cases, sites=sites)
