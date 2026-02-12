(function(){
  const page = document.body.getAttribute('data-page');

  const storage = {
    saveUser(user){ localStorage.setItem('cq_user', JSON.stringify(user)); },
    getUser(){ try { return JSON.parse(localStorage.getItem('cq_user')||'null'); } catch { return null; } },
    clearUser(){ localStorage.removeItem('cq_user'); },
    setCurrentSubject(id){ localStorage.setItem('cq_subject', id); },
    getCurrentSubject(){ return localStorage.getItem('cq_subject'); },
    saveResult(result){ localStorage.setItem('cq_result', JSON.stringify(result)); },
    getResult(){ try { return JSON.parse(localStorage.getItem('cq_result')||'null'); } catch { return null; } },
  };

  const subjects = {
    python: {
      title: 'Python',
      questions: [
        { q: 'Which data type is immutable in Python?', options: ['List', 'Dictionary', 'Set', 'Tuple'], answer: 3 },
        { q: 'What does the len() function return?', options: ['Size of object', 'Memory address', 'Type of object', 'Number of functions'], answer: 0 },
        { q: 'Which keyword is used to define a function?', options: ['func', 'def', 'lambda', 'function'], answer: 1 },
        { q: 'What is list comprehension?', options: ['A loop type', 'A function', 'A concise way to create lists', 'A module'], answer: 2 },
        { q: 'Which library is used for data analysis?', options: ['matplotlib', 'numpy', 'pandas', 'requests'], answer: 2 },
      ]
    },
    java: {
      title: 'Java',
      questions: [
        { q: 'Which is not a Java primitive type?', options: ['int', 'String', 'boolean', 'double'], answer: 1 },
        { q: 'Which keyword prevents inheritance?', options: ['static', 'final', 'private', 'abstract'], answer: 1 },
        { q: 'Which collection does not allow duplicates?', options: ['List', 'Map', 'Set', 'Queue'], answer: 2 },
        { q: 'JVM stands for?', options: ['Java Virtual Machine', 'Java Variable Method', 'Joint Virtual Module', 'Java Version Manager'], answer: 0 },
      ]
    },
    c: {
      title: 'C',
      questions: [
        { q: 'Which header is needed for printf?', options: ['stdlib.h', 'string.h', 'stdio.h', 'math.h'], answer: 2 },
        { q: 'Which symbol accesses a pointer’s value?', options: ['&', '*', '#', '%'], answer: 1 },
        { q: 'Array indexing in C starts at?', options: ['0', '1', 'Depends on compiler', 'User-defined'], answer: 0 },
      ]
    },
    ds: {
      title: 'Data Structures',
      questions: [
        { q: 'Which data structure uses FIFO?', options: ['Stack', 'Queue', 'Tree', 'Graph'], answer: 1 },
        { q: 'In-order traversal applies to?', options: ['Arrays', 'Stacks', 'Binary Trees', 'Hash Tables'], answer: 2 },
        { q: 'Which has O(1) average lookup?', options: ['Array', 'Linked List', 'Hash Map', 'Binary Search Tree'], answer: 2 },
        { q: 'Which is used for backtracking?', options: ['Queue', 'Stack', 'Heap', 'Deque'], answer: 1 },
        { q: 'Which is a balanced BST?', options: ['AVL Tree', 'Trie', 'B-Tree', 'Segment Tree'], answer: 0 },
        { q: 'Graph shortest path algorithm?', options: ['Kruskal', 'Prim', 'Dijkstra', 'DFS'], answer: 2 },
      ]
    }
  };

  // Build a mixed subject that samples from all
  function buildMixed(count=10){
    // flatten all questions with subject labels
    const pool = Object.entries(subjects).flatMap(([sid, s]) => s.questions.map(q => ({...q, _sid: sid})));
    // Fisher-Yates shuffle
    for(let i=pool.length-1;i>0;i--){
      const j = Math.floor(Math.random()*(i+1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    const chosen = pool.slice(0, Math.min(count, pool.length));
    return { title: 'Mixed', questions: chosen };
  }

  function requireUserOrRedirect(){
    const user = storage.getUser();
    if(!user){ window.location.replace('index.html'); return null; }
    return user;
  }

  function setYear(){ const y=document.getElementById('year'); if(y) y.textContent = new Date().getFullYear(); }
  setYear();

  // LOGIN PAGE
  if(page === 'login'){
    const form = document.getElementById('loginForm');
    form?.addEventListener('submit', (e)=>{
      e.preventDefault();
      const data = new FormData(form);
      const user = {
        name: String(data.get('name')||'').trim(),
        email: String(data.get('email')||'').trim(),
        password: String(data.get('password')||'')
      };
      if(!user.name || !user.email || !user.password){ return; }
      storage.saveUser({ name: user.name, email: user.email });
      window.location.href = 'subjects.html';
    });
  }

  // SUBJECTS PAGE
  if(page === 'subjects'){
    const user = requireUserOrRedirect();
    if(!user) return;
    const welcome = document.getElementById('welcomeText');
    if(welcome) welcome.textContent = `Logged in as ${user.name} • ${user.email}`;

    document.getElementById('logoutBtn')?.addEventListener('click', ()=>{
      storage.clearUser();
      window.location.href = 'index.html';
    });

    document.querySelectorAll('.subject').forEach(btn=>{
      btn.addEventListener('click', ()=>{
        const id = btn.getAttribute('data-subject');
        storage.setCurrentSubject(id);
        window.location.href = 'quiz.html';
      })
    });
  }

  // QUIZ PAGE
  if(page === 'quiz'){
    const user = requireUserOrRedirect();
    if(!user) return;
    const subjectId = storage.getCurrentSubject();
    if(!subjectId){ window.location.replace('subjects.html'); return; }
    const subject = subjectId === 'mixed' ? buildMixed(10) : subjects[subjectId];
    if(!subject){ window.location.replace('subjects.html'); return; }

    const qTitle = document.getElementById('quizSubject');
    const progressText = document.getElementById('progressText');
    const questionPill = document.getElementById('questionPill');
    const questionText = document.getElementById('questionText');
    const form = document.getElementById('optionsForm');
    const submitBtn = document.getElementById('submitBtn');
    const nextBtn = document.getElementById('nextBtn');
    document.getElementById('exitBtn')?.addEventListener('click', ()=>{ window.location.href='subjects.html'; });

    let index = 0;
    let score = 0;
    let locked = false;

    function render(){
      const total = subject.questions.length;
      const q = subject.questions[index];
      qTitle.textContent = `${subject.title} Quiz`;
      progressText.textContent = `Question ${index+1} of ${total}`;
      questionPill.textContent = `Q${index+1}`;
      questionText.textContent = q.q;
      form.innerHTML = '';
      q.options.forEach((opt, i)=>{
        const id = `opt-${i}`;
        const wrapper = document.createElement('label');
        wrapper.className = 'option';
        wrapper.innerHTML = `<input type="radio" name="opt" value="${i}" id="${id}"> <span>${opt}</span>`;
        form.appendChild(wrapper);
      });
      locked = false;
      submitBtn.disabled = false;
      nextBtn.disabled = true;
    }

    function highlight(correctIndex, chosenIndex){
      const nodes = Array.from(form.querySelectorAll('.option'));
      nodes.forEach((node, i)=>{
        if(i === correctIndex){ node.classList.add('correct'); }
        if(chosenIndex !== null && i === chosenIndex && chosenIndex !== correctIndex){ node.classList.add('wrong'); }
        const input = node.querySelector('input');
        if(input) input.disabled = true;
      });
    }

    submitBtn?.addEventListener('click', (e)=>{
      e.preventDefault();
      if(locked) return;
      const data = new FormData(form);
      const val = data.get('opt');
      if(val === null) return; // require selection
      const chosen = Number(val);
      const correct = subject.questions[index].answer;
      if(chosen === correct) score++;
      highlight(correct, chosen);
      locked = true;
      submitBtn.disabled = true;
      nextBtn.disabled = false;
    });

    nextBtn?.addEventListener('click', (e)=>{
      e.preventDefault();
      if(!locked) return;
      index++;
      if(index >= subject.questions.length){
        const total = subject.questions.length;
        storage.saveResult({ subjectId, subjectTitle: subject.title, score, total, name: user.name });
        window.location.href = 'result.html';
      } else {
        render();
      }
    });

    render();
  }

  // RESULT PAGE
  if(page === 'result'){
    const result = storage.getResult();
    if(!result){ window.location.replace('subjects.html'); return; }
    const pct = Math.round((result.score / result.total) * 100);
    const scoreText = document.getElementById('scoreText');
    const fill = document.getElementById('scoreFill');
    const title = document.getElementById('resultTitle');
    const detail = document.getElementById('resultDetail');
    scoreText.textContent = `${pct}%`;
    fill.style.background = `conic-gradient(var(--primary) ${pct*3.6}deg, rgba(255,255,255,0.1) 0deg)`;
    title.textContent = pct >= 80 ? 'Excellent!' : pct >= 50 ? 'Nice work!' : 'Keep going!';
    detail.textContent = `${result.name}, you scored ${result.score} out of ${result.total} in ${result.subjectTitle}.`;
  }
})();


