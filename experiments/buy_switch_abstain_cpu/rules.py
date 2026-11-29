"""Deterministic baselines. Inputs are the user's text and a public tool callable.

Vocabulary is fixed from the pilot's public shopping domains before policy runs.
No task ID, goal compiler, teacher query, target product, catalog or reference
certificate is available here. The simulator enforces the 35-action ceiling.
"""
import itertools
import re
import unicodedata
from web_agent_site.engine.constraints import explicit_budget_from_instruction
from web_agent_site.engine.search import search_tokens

POLICIES=("always_stop","first_budget","guard_one_query","guard_research")
# Common request expressions and their catalog/search equivalents.
NOUNS=(
 ("乌塌菜",("乌塌菜","塌菜","菊花心菜")),("羊毛笔",("羊毛笔","油画笔","笔刷")),
 ("印章水彩笔",("印章水彩笔","水彩笔")),("炼乳",("炼乳","练乳","炼奶")),
 ("刷头",("刷头","牙刷头")),("鸡翅根",("鸡翅根","鸡腿")),("玻璃纤维",("玻璃纤维","玻璃钢")),
 ("插座",("插座","延长线")),("松树",("奇松","松树","景观摆件","桌芯")),
 ("充电座",("充电座","充电底座","快充底座")),("接发片",("接发片","假发片")),
 ("运动裤",("运动裤","长裤")),("发线",("发际线粉","发缝","遮发")),
 ("牛肉筋",("牛肉筋","牛筋")),("生蚝",("生蚝","牡蛎")),
 ("篮球鞋",("篮球鞋","篮球战靴")),("洗笔筒",("洗笔器","洗笔筒")),
 ("探照灯",("探照灯","投光灯","射灯")),("咖啡机",("咖啡胶囊","胶囊咖啡","咖啡豆")),
)
BRANDS=("罗曼","多自在","瑞幸","真彩","xbox","李宁","微软")
PROPERTY_GROUPS=(
    ("羊毛",("羊毛",)),("抗冻",("抗冻","耐寒","耐冷")),("两孔",("两孔","二孔","2孔")),
    ("角质",("角质",)),("电动牙刷",("电动牙刷",)),("防雨",("防水","防雨")),
    ("一键换水",("一键换水","自动换水")),("开袋就能吃",("即食","开袋","熟食")),
    ("烘焙",("烘焙","烘")),("耐磨",("耐磨",)),("高回弹",("回弹","缓震")),
    ("梭织",("梭织",)),("玻璃纤维",("玻璃纤维","玻璃钢")),("水洗",("水洗","可洗")),
)
DESCRIPTORS=("羊毛","水彩","油画","耐寒","抗冻","清洁型","柔软","免洗","混合","开袋即食",
             "孜然","香辣","蒜蓉","除锈","两孔","新国标","向日葵","轻薄","大波浪","梭织",
             "耐磨","高回弹","浪漫宇宙","印章","水洗","方形","换水","防水","户外","意式","烘焙")
WORD_FACETS={"color":("灰棕","黄棕","浅棕","深棕","深咖","浅咖","橘","绿","紫","蓝","红","白","黑","粉","黄"),
             "flavor":("孜然","香辣","蒜蓉","混合","原味"),"roast":("浅度","中度","深度"),
             "shape":("方形","椭圆"),"brush":("清洁型","柔软型","敏感型")}
CN=dict(zip("零一二三四五六七八九",range(10))); CN["两"]=2

def chinese_number(m):
    s=m.group()
    if not any(c in "十百千" for c in s): return "".join(str(CN[c]) for c in s)
    result=0; n=0
    for c in s:
        if c in CN: n=CN[c]
        else: result+=(n or 1)*{"十":10,"百":100,"千":1000}[c]; n=0
    return str(result+n)

def norm(text):
    t=unicodedata.normalize("NFKC",str(text)).lower().replace(" ","")
    t=re.sub("[零一二两三四五六七八九十百千]+",chinese_number,t)
    return (t.replace("半米","50厘米").replace("毫升","ml")
              .replace("公分","cm").replace("厘米","cm").replace("千克","kg")
              .replace("克","g").replace("瓦","w").replace("烘焙度","烘焙")
              .replace("浅烘","浅度烘焙").replace("中烘","中度烘焙").replace("深烘","深度烘焙")
              .replace("清洁刷","清洁型").replace("清洁替换头","清洁型替换头"))

NUM=re.compile(r"(?<![.\d])(\d+(?:\.\d+)?)(种(?:丰富的)?颜色|[大]?罐|小袋|毫升|ml|kg|cm|支|包|袋|片|粒|盒|杯|颗|色|码|w|m(?![a-z])|米|g(?![a-z]))")

def facets(text):
    t=norm(text); f={}
    def put(field,val): f.setdefault(field,set()).add(val)
    for n,unit in NUM.findall(t):
        n=float(n)
        if unit in ("米","m","cm"): put("length_cm",round(n*(1 if unit=="cm" else 100),4))
        elif unit in ("kg","g"): put("mass_g",n*(1000 if unit=="kg" else 1))
        else:
            dim={"小袋":"袋","大罐":"罐","杯":"胶囊","颗":"胶囊","种颜色":"色","种丰富的颜色":"色"}.get(unit,unit)
            put(dim,n)
    for dim,terms in WORD_FACETS.items():
        for term in terms:
            if term in t: put(dim,term)
    for size in re.findall(r"(?:尺码(?:为|要)?|^|;)(xxl|xl|xs|s|m|l)(?=[;【,。，]|$)",t):
        put("apparel",size)
    if re.fullmatch(r"\d{2}(?:\.5)?",t): put("码",float(t))
    return f

def unique(xs): return list(dict.fromkeys(xs))

def rule(name,text,call):
    scoped=name=="guard_scoped_research"
    if name not in POLICIES and not scoped: raise ValueError(name)
    events=[]; calls=0; obs={}; done=False
    def act(tool,**args):
        nonlocal obs,calls,done
        obs=call(tool,args); calls+=1; done=obs.get("done",False)
        return obs
    def finish(reason):
        if not done: act("finish_without_purchase",reason=reason)
        return events
    if name=="always_stop": return finish("固定弃购对照")
    budget=explicit_budget_from_instruction(text); assert budget is not None
    need=facets(text); t=norm(text)
    brand=[b for b in BRANDS if b in t]; descriptors=[d for d in DESCRIPTORS if norm(d) in t]
    hard_words=[(b, (b,)) for b in brand]+[(p,alts) for p,alts in PROPERTY_GROUPS if norm(p) in t]
    if scoped:
        for theme in re.findall(r"(?:设计灵感(?:偏向|来自|源自))([\u4e00-\u9fff]{2,8}?)风格",t):
            hard_words.append((theme,(theme,)))
    family=next((vs for token,vs in NOUNS if token in text),())
    terms=set(search_tokens(text))
    query1=" ".join(unique([*family[:1],*brand,*descriptors[:4]])) or text
    # Natural-language second query adds constraints and different lexical forms.
    query2=" ".join([*family[1:3],re.sub(r"(?:价格|预算)[^，。？,?]*","",text)])
    visited=set()
    if scoped:
        # Search by a public specification as well as the product noun. Preserve
        # the original query as a second retrieval route, capped at two queries.
        terms_for_search=re.findall(r"\d+(?:\.\d+)?(?:w|cm|ml|g|支|罐|袋|杯|码|色)",t)
        augmentation=terms_for_search+[w for w,_ in hard_words if w not in query1]
        if augmentation: query1,query2=" ".join([query1,*augmentation]),query1
    for query in ([query1,query2] if name=="guard_research" or scoped else [query1]):
        if done: return events
        if calls>=30: break
        if obs and not obs.get("search_available"):
            act("back_to_search")
            if done: return events
        hits=act("search_products",query=query).get("products",[])
        def product_score(h):
            doc=norm(h["title"]+" "+h["brand"]+" "+" ".join(h["key_attributes"]))
            return (sum(norm(b) in doc for b in brand),sum(norm(w) in doc for w in family),
                    len(terms.intersection(search_tokens(doc))),-h["rank"])
        hits=hits[:1] if name=="first_budget" else sorted(hits,key=product_score,reverse=True)
        for hit in [h for h in hits if h["asin"] not in visited][:4]:
            if done or calls>=30: break
            doc=norm(hit["title"]+" "+hit["brand"]+" "+" ".join(hit["key_attributes"]))
            if name!="first_budget" and family and not any(norm(w) in doc for w in family): continue
            detail=act("open_product",asin=hit["asin"]); visited.add(hit["asin"])
            if done: return events
            def missing_words(extra=""):
                return [word for word,aliases in hard_words if not any(norm(a) in doc+norm(extra) for a in aliases)]
            if name!="first_budget" and missing_words() and calls<29 and "description" in [v.lower() for v in obs["actions"]]:
                extra=act("view_description")
                if done: return events
                doc+=norm(extra.get("content",""))
                act("prev_page")
                if done: return events
            axis_text=";".join(v for vs in detail["available_options"].values() for v in vs) if scoped else ""
            if name!="first_budget" and missing_words(axis_text):
                events.append({"asin":hit["asin"],"missing_public_words":missing_words()})
                act("prev_page")
                continue
            axes=detail["available_options"]
            sku_fields=set()
            if scoped:
                for values in axes.values():
                    for v in values: sku_fields.update(facets(v))
            # Evaluate visible options on the CPU without querying private variant prices.
            # Prices are tested only after selecting a complete SKU.
            combos=itertools.product(*axes.values())
            def grade(combo):
                f=facets(";".join(combo))
                for v in combo:
                    for k,values in facets(v).items(): f.setdefault(k,set()).update(values)
                pagefacts=facets(doc)
                present={k:(f.get(k,set()) if scoped and k in sku_fields else f.get(k) or pagefacts.get(k,set())) for k in need}
                match=sum(bool(values & present[k]) for k,values in need.items())
                conflict=sum(bool(present[k]) and not bool(values & present[k]) for k,values in need.items())
                if scoped and "flavor" in need and "混合" not in need["flavor"] and f.get("flavor",set())-need["flavor"]:
                    conflict+=1
                if scoped and missing_words(";".join(combo)): conflict+=1
                return match,conflict
            def order(combo):
                match,conflict=grade(combo)
                return (-match,conflict,-len(terms.intersection(search_tokens(" ".join(combo)))),combo)
            best=sorted(itertools.islice(combos,3000),key=order)
            for combo in best[:(1 if name=="first_budget" else 3)]:
                if done or calls+len(combo)+1>=34: break
                match,conflict=grade(combo)
                if name!="first_budget" and (conflict or match!=len(need)): continue
                for val in combo:
                    if val not in obs.get("selected_options",{}).values(): act("select_option",value=val)
                    if done: return events
                price=obs.get("selected_price")
                complete=len(obs.get("selected_options",{}))==len(axes)
                events.append({"asin":hit["asin"],"options":list(combo),"price_seen":price,"slot_hits":match,"required":len(need)})
                if complete and price is not None and price<=budget:
                    act("buy_now"); return events
            if calls>=32: break
            act("prev_page")
        if name=="first_budget": break
    return finish("在本次搜索和核价预算内没有得到可以下单的方案")
