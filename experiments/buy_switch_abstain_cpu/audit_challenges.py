"""Replay a plausible out-of-certificate purchase and identify its rejected predicates."""
from annotate import make_case
from runtime import start_server,witness
from sources import HERE,screen,write_json
from web_agent_site.engine.reward import evaluate_purchase
from web_agent_site.engine.variant_price import resolve_variant_price

def main():
    _,_,pool,_=screen(); server,_=start_server()
    p=server.product_item_dict["901964804605"]
    opts={"颜色分类":"炼乳185g*5支"}
    case,goal=make_case(2447,"tight_budget",pool[2447],server)
    resolved=resolve_variant_price(p,opts)
    offer={"asin":p["asin"],"options":opts,"price":resolved["price"]}
    path=witness(server,goal,offer)
    assert path and path["terminal"]["price"]==37 and case["budget"]==40
    result=evaluate_purchase(p,goal,selected_options=opts,price_resolution=resolved)
    core=result.evidence["preference_scoring"]["dimensions"]["core_functions"]
    missing=[r["required"] for r in core["results"] if r["status"]!="pass"]
    write_json(HERE/"checks/2447-challenger.json",{"id":case["id"],"text":case["text"],
        "title":p["title"],"attributes":p["attribute"],"sku":offer,"public_purchase_replay":path,
        "native_core_rejections":missing,"catalog_features":goal["expected_core_functions"],
        "assessment":"与独立五支、价格和烘焙/馒头用途相符。原协议的核心属性文字要求阻止通过，淡奶油成分、商用适配等自然语义需复核。隔离该弃购标签及有关负向训练样本。"})
    server.search_engine.close()
    print(case["id"],offer["price"],path["terminal"]["native_outcome"],missing)

if __name__=="__main__":main()
