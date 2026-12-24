"""Public adapter for an operator-configured, OpenAI-compatible HTTPS endpoint."""
import os,json,urllib.request,urllib.parse

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError("Planner redirects disabled")

class MaaSClient:
    def __init__(self,read_timeout=30,**kwargs):
        self.timeout=read_timeout
        self.planner_model=os.environ.get("AF3_MODEL","deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.fallback_model=None

    def _call_once(self,model,messages,temperature,max_tokens,extra_body=None,**kwargs):
        endpoint=os.environ["AF3_CHAT_URL"]
        if urllib.parse.urlparse(endpoint).scheme!="https":
            raise ValueError("HTTPS required")
        body=dict(model=os.environ.get("AF3_MODEL",model),messages=messages,
                  temperature=temperature,max_tokens=max_tokens)
        if os.getenv("AF3_EXTRA_BODY")=="1":body.update(extra_body or {})
        headers={"Authorization":"Bearer "+os.environ["AF3_CHAT_KEY"],"Content-Type":"application/json"}
        request=urllib.request.Request(endpoint,data=json.dumps(body).encode(),headers=headers)
        with urllib.request.build_opener(NoRedirect()).open(request,timeout=self.timeout) as response:
            data=json.load(response)
        return data["choices"][0]["message"]["content"]
