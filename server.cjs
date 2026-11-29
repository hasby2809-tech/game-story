const http=require("http");
const fs=require("fs");
const path=require("path");
const root=process.argv[2]||process.cwd();
const port=Number(process.argv[3]||8765);
const types={".html":"text/html",".js":"text/javascript",".css":"text/css",".png":"image/png",".jpg":"image/jpeg",".json":"application/json"};
http.createServer((req,res)=>{
  let p=decodeURIComponent(req.url.split("?")[0]);
  if(p==="/") p="/index.html";
  const f=path.join(root,p);
  fs.readFile(f,(e,d)=>{
    if(e){ res.writeHead(404); res.end("404"); return; }
    res.writeHead(200,{"Content-Type":types[path.extname(f)]||"application/octet-stream","Cache-Control":"no-store"});
    res.end(d);
  });
}).listen(port,"127.0.0.1",()=>console.log("listening "+port));