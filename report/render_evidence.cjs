const fs=require('fs');
const path=require('path');
const {chromium}=require('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1117-835-0_26.1117.835.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/playwright');
(async()=>{
 const items=JSON.parse(fs.readFileSync(path.join(__dirname,'assets/screenshots.json'),'utf8'));
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 const page=await browser.newPage({viewport:{width:900,height:100},deviceScaleFactor:1.5});
 for(const item of items){
  await page.goto('file:///'+item.html.replace(/\\/g,'/'));
  await page.screenshot({path:item.png,fullPage:true});
  process.stdout.write(path.basename(item.png)+'\n');
 }
 await browser.close();
})();
