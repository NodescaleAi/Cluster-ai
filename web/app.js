const form=document.querySelector("#chat-form");
const promptBox=document.querySelector("#prompt");
const sendButton=document.querySelector("#send");
const researchButton=document.querySelector("#research");
const messagesEl=document.querySelector("#messages");
const welcome=document.querySelector("#welcome");
const connection=document.querySelector("#connection");
const history=[];
const API_BASE=(window.CLUSTER_AI_API_BASE||"").replace(/\\/+$/,"");
const STATIC_HOST=location.hostname.endsWith("github.io");
const STATIC_ONLY=STATIC_HOST&&!API_BASE;
let busy=false;
function addMessage(role,text){
  welcome.classList.add("hidden");
  const row=document.createElement("article");row.className="message "+role;
  const avatar=document.createElement("div");avatar.className="avatar";avatar.textContent=role==="assistant"?"C":"Y";
  const body=document.createElement("div");body.className="message-body";
  const name=document.createElement("div");name.className="message-name";name.textContent=role==="assistant"?"Cluster AI":"You";
  const content=document.createElement("div");content.className="message-text";content.textContent=text;
  body.append(name,content);row.append(avatar,body);messagesEl.append(row);row.scrollIntoView({behavior:"smooth",block:"end"});return content;
}
function setBusy(value){busy=value;sendButton.disabled=value;researchButton.disabled=value;promptBox.disabled=value;}
async function deepSearch(text){
  const query=text.trim();if(!query||busy)return;
  if(STATIC_ONLY){addMessage("user",query);addMessage("assistant","Deep Search needs the Python model server. GitHub Pages only hosts this interface.");return;}
  addMessage("user","Deep Search: "+query);promptBox.value="";promptBox.style.height="auto";setBusy(true);
  const output=addMessage("assistant","Searching multiple web queries and preparing a sourced answer…");output.classList.add("typing");
  try{
    const response=await fetch(`${API_BASE}/api/research`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({query})});
    const data=await response.json();if(!response.ok)throw new Error(data.error||"Research request failed");
    output.textContent=data.reply||"The model returned an empty response.";output.classList.remove("typing");
    if(Array.isArray(data.sources)&&data.sources.length){
      const list=document.createElement("div");list.className="research-sources";
      const heading=document.createElement("strong");heading.textContent="Sources";list.append(heading);
      data.sources.forEach((source,index)=>{const link=document.createElement("a");link.href=source.url;link.target="_blank";link.rel="noopener noreferrer";link.textContent="["+(index+1)+"] "+(source.title||source.domain);list.append(link);});
      output.parentElement.append(list);
    }
    history.length=0;
  }catch(error){output.textContent="Deep Search failed: "+error.message;output.classList.add("error");output.classList.remove("typing");}
  finally{setBusy(false);promptBox.focus();}
}
async function checkHealth(){
  if(STATIC_ONLY){connection.classList.add("offline");connection.querySelector("span").textContent="Website online · model backend not connected";return;}
  try{const response=await fetch(`${API_BASE}/api/health`);if(!response.ok)throw new Error("offline");const data=await response.json();
    connection.classList.add("online");connection.classList.remove("offline");connection.querySelector("span").textContent="Connected · "+data.device;
  }catch{connection.classList.add("offline");connection.classList.remove("online");connection.querySelector("span").textContent="Model server offline";}
}
async function sendMessage(text){
  const clean=text.trim();if(!clean||busy)return;
  if(STATIC_ONLY){addMessage("user",clean);addMessage("assistant","The Cluster AI website is live, but its Python model server is not connected yet. The GitHub Pages version hosts the interface only.");return;}
  addMessage("user",clean);history.push({role:"user",content:clean});promptBox.value="";promptBox.style.height="auto";setBusy(true);
  const typing=addMessage("assistant","Cluster AI is generating…");typing.classList.add("typing");
  try{
    const response=await fetch(`${API_BASE}/api/chat`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({messages:history.slice(-8)})});
    const data=await response.json();if(!response.ok)throw new Error(data.error||"Request failed");
    typing.textContent=data.reply||"(The model returned an empty response.)";typing.classList.remove("typing");history.push({role:"assistant",content:data.reply||""});
  }catch(error){typing.textContent="Could not generate a reply: "+error.message+". Check that the local Cluster AI server is running.";typing.classList.add("error");typing.classList.remove("typing");}
  finally{setBusy(false);promptBox.focus();}
}
form.addEventListener("submit",event=>{event.preventDefault();sendMessage(promptBox.value);});
researchButton.addEventListener("click",()=>deepSearch(promptBox.value));
promptBox.addEventListener("input",()=>{promptBox.style.height="auto";promptBox.style.height=Math.min(promptBox.scrollHeight,140)+"px";});
promptBox.addEventListener("keydown",event=>{if(event.key==="Enter"&&!event.shiftKey){event.preventDefault();form.requestSubmit();}});
document.querySelectorAll(".suggestion").forEach(button=>button.addEventListener("click",()=>sendMessage(button.dataset.prompt)));
document.querySelector("#new-chat").addEventListener("click",()=>{history.length=0;messagesEl.replaceChildren();welcome.classList.remove("hidden");document.querySelector("#sidebar").classList.remove("open");});
document.querySelector("#mobile-menu").addEventListener("click",()=>document.querySelector("#sidebar").classList.toggle("open"));
checkHealth();
