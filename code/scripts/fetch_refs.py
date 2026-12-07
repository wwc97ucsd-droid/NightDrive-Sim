"""Resolve the reference list against Crossref and emit BibTeX.

Titles are curated by hand; Crossref supplies authoritative metadata.
"""
import json
import re
import time
import urllib.parse
import urllib.request

REFS = [
    ("land1971", "Lightness and retinex theory"),
    ("jobson1997", "A multiscale retinex for bridging the gap between color images and the human observation of scenes"),
    ("guo2017lime", "LIME: Low-light image enhancement via illumination map estimation"),
    ("wei2018retinex", "Deep retinex decomposition for low-light enhancement"),
    ("zhang2019kind", "Kindling the darkness: a practical low-light image enhancer"),
    ("jiang2021enlightengan", "EnlightenGAN: Deep light enhancement without paired supervision"),
    ("guo2020zerodce", "Zero-reference deep curve estimation for low-light image enhancement"),
    ("liu2021ruas", "Retinex-inspired unrolling with cooperative prior architecture search for low-light image enhancement"),
    ("ma2022sci", "Toward fast, flexible, and robust low-light image enhancement"),
    ("wu2022uretinex", "URetinex-Net: Retinex-based deep unfolding network for low-light image enhancement"),
    ("cai2023retinexformer", "Retinexformer: One-stage retinex-based transformer for low-light image enhancement"),
    ("xu2022snr", "SNR-aware low-light image enhancement"),
    ("wang2022llflow", "Low-light image enhancement with normalizing flow"),
    ("mertens2007exposure", "Exposure fusion"),
    ("reinhard2002photographic", "Photographic tone reproduction for digital images"),
    ("he2011dark", "Single image haze removal using dark channel prior"),
    ("he2010guided", "Guided image filtering"),
    ("dabov2007bm3d", "Image denoising by sparse 3-D transform-domain collaborative filtering"),
    ("foi2008noise", "Practical Poissonian-Gaussian noise modeling and fitting for single-image raw-data"),
    ("anscombe1948", "The transformation of Poisson, binomial and negative-binomial data"),
    ("buades2005nlm", "A non-local algorithm for image denoising"),
    ("loh2019exdark", "Getting to know low-light images with the exclusively dark dataset"),
    ("yu2020bdd100k", "BDD100K: A diverse driving dataset for heterogeneous multitask learning"),
    ("caesar2020nuscenes", "nuScenes: A multimodal dataset for autonomous driving"),
    ("geiger2012kitti", "Are we ready for autonomous driving? The KITTI vision benchmark suite"),
    ("cordts2016cityscapes", "The Cityscapes dataset for semantic urban scene understanding"),
    ("sakaridis2018guided", "Guided curriculum model adaptation and uncertainty-aware evaluation for semantic segmentation of nighttime images"),
    ("sakaridis2021acdc", "ACDC: The adverse conditions dataset with correspondences for semantic driving scene understanding"),
    ("wu2021dannet", "DANNet: A one-stage domain adaptation network for unsupervised nighttime semantic segmentation"),
    ("ren2015faster", "Faster R-CNN: Towards real-time object detection with region proposal networks"),
    ("redmon2016yolo", "You only look once: Unified, real-time object detection"),
    ("lin2017focal", "Focal loss for dense object detection"),
    ("lin2017fpn", "Feature pyramid networks for object detection"),
    ("tian2019fcos", "FCOS: Fully convolutional one-stage object detection"),
    ("zhou2019centernet", "Objects as points"),
    ("law2018cornernet", "CornerNet: Detecting objects as paired keypoints"),
    ("carion2020detr", "End-to-end object detection with transformers"),
    ("everingham2010voc", "The PASCAL visual object classes (VOC) challenge"),
    ("lin2014coco", "Microsoft COCO: Common objects in context"),
    ("ge2021ota", "OTA: Optimal transport assignment for object detection"),
    ("li2020gfl", "Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection"),
    ("liu2016ssd", "SSD: Single shot multibox detector"),
    ("he2016resnet", "Deep residual learning for image recognition"),
    ("ioffe2015bn", "Batch normalization: Accelerating deep network training by reducing internal covariate shift"),
    ("loshchilov2019adamw", "Decoupled weight decay regularization"),
    ("guo2017calibration", "On calibration of modern neural networks"),
    ("nixon2019calibration", "Measuring calibration in deep learning"),
    ("ganin2015dann", "Unsupervised domain adaptation by backpropagation"),
    ("ferwerda1996", "A model of visual adaptation for realistic image synthesis"),
    ("zhu2017cyclegan", "Unpaired image-to-image translation using cycle-consistent adversarial networks"),
]


def q(title):
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(
        {"query.bibliographic": title, "rows": 3, "select": "DOI,title,author,issued,container-title,volume,issue,page,type,publisher,event"})
    req = urllib.request.Request(url, headers={"User-Agent": "RefCheck/1.0 (mailto:muque89647379315@163.com)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["message"]["items"]


def clean(s):
    s = re.sub(r"<[^>]+>", "", s or "")
    s = s.replace("{", "").replace("}", "").replace("&", r"\&")
    return s.strip()


def main():
    out = []
    for key, title in REFS:
        try:
            items = q(title)
        except Exception as e:
            print("FAIL", key, e)
            out.append(f"% FAILED {key}: {title}")
            continue
        best = None
        for it in items:
            t = clean((it.get("title") or [""])[0])
            if t and (t.lower()[:40] in title.lower() or title.lower()[:40] in t.lower()):
                best = it
                break
        if best is None:
            best = items[0] if items else None
        if best is None:
            out.append(f"% NOT FOUND {key}: {title}")
            continue
        t = clean((best.get("title") or [title])[0])
        authors = []
        for a in best.get("author", [])[:8]:
            fam = clean(a.get("family", "")); giv = clean(a.get("given", ""))
            if fam:
                authors.append(f"{fam}, {giv}".strip(", "))
        year = best.get("issued", {}).get("date-parts", [[None]])[0][0]
        cont = clean((best.get("container-title") or [""])[0])
        typ = best.get("type", "")
        entry = "article" if typ == "journal-article" else "inproceedings"
        fields = {
            "author": " and ".join(authors),
            "title": "{" + t + "}",
            "year": str(year) if year else "",
            "journal" if entry == "article" else "booktitle": cont,
            "volume": best.get("volume", ""),
            "number": best.get("issue", ""),
            "pages": clean(best.get("page", "")).replace("-", "--"),
            "doi": best.get("DOI", ""),
        }
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
        out.append(f"@{entry}{{{key},\n{body}\n}}")
        print("OK", key, year, t[:70])
        time.sleep(1.0)
    with open("submission/manuscript/refs_auto.bib", "w", encoding="utf-8") as f:
        f.write("\n\n".join(out))


if __name__ == "__main__":
    main()
