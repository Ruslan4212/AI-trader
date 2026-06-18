[12:23:11.027] ERROR (#10938): failed {
  ref: "err_e4017b3e",
  error: 166 | "@src/auth.ts can you add refresh token support" \u2192 Auth refresh token support
167 | "@utils/parser.ts this is broken" \u2192 Parser bug fix
168 | "look at @config.json" \u2192 Config review
169 | "@App.tsx add dark mode toggle" \u2192 Dark mode toggle in App
170 | </examples>
171 | `;import j from"path";var Ne=o.Struct({name:o.String,description:o.optional(o.String),mode:o.Literals(["subagent","primary","all"]),native:o.optional(o.Boolean),hidden:o.optional(o.Boolean),topP:o.optional(o.Finite),temperature:o.optional(o.Finite),color:o.optional(o.String),permission:Ae.Ruleset,model:o.optional(o.Struct({modelID:ve.ID,providerID:xe.ID})),variant:o.optional(o.String),prompt:o.optional(o.String),options:o.Record(o.String,o.Unknown),steps:o.optional(o.Finite)}).annotate({identifier:"Agent"}),ue=o.Struct({identifier:o.String,whenToUse:o.String,systemPrompt:o.String});class F extends Z.Service()("@opencode/Agent"){}var Te=ge(F),P=w.effect(F,t.gen(function*(){let c=yield*C.Service,W=yield*N.Service,G=yield*X.Service,f=yield*T.Service,D=yield*Q.Service,u=yield*R,h=yield*z.make(t.fn("Agent.state")(function*(i){let g=yield*c.get(),y=yield*f.dirs(),k=yield*t.gen(function*(){return yield*(yield*ze.Service).wait(),(yield*(yield*Ue.Service).list()).map((n)=>n.path)}).pipe(t.provide(u.get(je.Ref.make({di

error: default agent "developer" not found
      at /$bunfs/root/chunk-mnqqk8ng.js:171:4733
      at ~effect/Effect/successCont (/$bunfs/root/chunk-624361m2.js:25:7810)
      at runLoop (/$bunfs/root/chunk-624361m2.js:25:2045)
      at evaluate (/$bunfs/root/chunk-624361m2.js:25:1435)
      at /$bunfs/root/chunk-624361m2.js:25:5664
      at aY (/$bunfs/root/chunk-624361m2.js:25:39087)
      at evaluate (/$bunfs/root/chunk-624361m2.js:25:1691)
      at /$bunfs/root/chunk-624361m2.js:25:5664
      at /$bunfs/root/chunk-624361m2.js:25:22490
      at evaluate (/$bunfs/root/chunk-624361m2.js:25:1691)
      at /$bunfs/root/chunk-624361m2.js:25:5664
      at /$bunfs/root/chunk-624361m2.js:25:22490
      at evaluate (/$bunfs/root/chunk-624361m2.js:25:1691)
      at /$bunfs/root/chunk-624361m2.js:25:5664
      at aY (/$bunfs/root/chunk-624361m2.js:25:39087)
      at ~effect/Effect/evaluate (/$bunfs/root/chunk-624361m2.js:25:4492)
      at runLoop (/$bunfs/root/chunk-624361m2.js:25:2045)
      at evaluate (/$bunfs/root/chunk-624361m2.js:25:1435)
      at /$bunfs/root/chunk-624361m2.js:25:5664
      at processTicksAndRejections (native:7:39)
,
  cause: "Error: default agent \"developer\" not found\n    at <anonymous> (/$bunfs/root/chunk-mnqqk8ng.js:171:4733)\n    at Agent.defaultInfo (/$bunfs/root/chunk-ra03028e.js:1029:2084)\n    at Agent.defaultInfo (definition) (/$bunfs/root/chunk-mnqqk8ng.js:171:5380)\n    at SessionPrompt.createUserMessage (/$bunfs/root/chunk-ra03028e.js:1030:363)\n    at SessionPrompt.createUserMessage (definition) (/$bunfs/root/chunk-ra03028e.js:1029:1983)\n    at SessionPrompt.prompt (/$bunfs/root/chunk-y4g75bcg.js:3:13187)\n    at SessionPrompt.prompt (definition) (/$bunfs/root/chunk-ra03028e.js:1030:247)\n    at SessionHttpApi.prompt (/$bunfs/root/chunk-y4g75bcg.js:2:79221)\n    at SessionHttpApi.prompt (definition) (/$bunfs/root/chunk-y4g75bcg.js:3:13099)",
}