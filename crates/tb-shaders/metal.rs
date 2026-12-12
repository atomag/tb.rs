use naga::{Block, Expression, Handle, Span, Statement};

/// Keep loop updates in the scope of the values that supply them.
///
/// Naga 30 emits MSL for the continuing block before it emits the body.
/// This bypasses the body's temporaries. A phi store can then expand an
/// entire expression tree or read a value that an earlier store changed.
/// Apply this pass after SPIR-V parsing and before validation.
pub fn normalize_metal_loops(module: &mut naga::Module) {
    let functions = module.functions.iter_mut().map(|(_, function)| function);
    let entries = module.entry_points.iter_mut().map(|entry| &mut entry.function);
    for function in functions.chain(entries) {
        let mut body = std::mem::take(&mut function.body);
        normalize_block(&mut body, function, &mut module.types);
        function.body = body;
    }
}

// Only count continues that target the enclosing loop. Nested loops consume
// their own continues, including those inside a switch.
fn normalize_block(
    block: &mut Block,
    function: &mut naga::Function,
    types: &mut naga::UniqueArena<naga::Type>,
) -> usize {
    let mut continues = 0;
    for statement in block.iter_mut() {
        match statement {
            Statement::Continue => continues += 1,
            Statement::Block(inner) => continues += normalize_block(inner, function, types),
            Statement::If { accept, reject, .. } => {
                continues += normalize_block(accept, function, types);
                continues += normalize_block(reject, function, types);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    continues += normalize_block(&mut case.body, function, types);
                }
            }
            Statement::Loop { body, continuing, break_if } => {
                let mut early = normalize_block(body, function, types);
                normalize_block(continuing, function, types);
                if continuing.is_empty() && break_if.is_none() {
                    continue;
                }
                match body.last() {
                    Some(Statement::Continue) => {
                        body.cull(body.len() - 1..);
                        early -= 1;
                    }
                    Some(Statement::Break | Statement::Return { .. } | Statement::Kill)
                        if early == 0 => continue,
                    _ => {}
                }
                if early != 0 {
                    redirect_continues(body, function, types);
                }
                // Keep every Emit in place relative to the stores. In particular,
                // the loads for parallel phi copies must precede their writes.
                body.append(continuing);
                if let Some(condition) = break_if.take() {
                    body.push(
                        Statement::If {
                            condition,
                            accept: Block::from_vec(vec![Statement::Break]),
                            reject: Block::new(),
                        },
                        Span::UNDEFINED,
                    );
                }
            }
            _ => {}
        }
    }
    continues
}

// An early continue skips the rest of the body but must still reach the
// shared updates and break test. Do not duplicate calls or their result IDs.
fn redirect_continues(
    body: &mut Block,
    function: &mut naga::Function,
    types: &mut naga::UniqueArena<naga::Type>,
) {
    let span = Span::UNDEFINED;
    let ty = types.insert(
        naga::Type { name: None, inner: naga::TypeInner::Scalar(naga::Scalar::BOOL) },
        span,
    );
    let local = function.local_variables.append(
        naga::LocalVariable { name: None, ty, init: None },
        span,
    );
    let expressions = &mut function.expressions;
    let pointer = expressions.append(Expression::LocalVariable(local), span);
    let clear = expressions.append(Expression::Literal(naga::Literal::Bool(false)), span);
    let set = expressions.append(Expression::Literal(naga::Literal::Bool(true)), span);
    let mut flag = ContinueFlag { expressions, pointer, set };
    flag.guard(body);
    body.splice(0..0, Block::from_vec(vec![Statement::Store { pointer, value: clear }]));
}

struct ContinueFlag<'a> {
    expressions: &'a mut naga::Arena<Expression>,
    pointer: Handle<Expression>,
    set: Handle<Expression>,
}

impl ContinueFlag<'_> {
    fn load(&mut self, block: &mut Block) -> Handle<Expression> {
        let value = self.expressions.append(
            Expression::Load { pointer: self.pointer },
            Span::UNDEFINED,
        );
        block.push(Statement::Emit(naga::Range::new_from_bounds(value, value)), Span::UNDEFINED);
        value
    }

    // Each guard encloses the remaining statements in the same block.
    // SPIR-V values used on every back edge dominate the first early exit.
    fn guard(&mut self, block: &mut Block) -> bool {
        let mut statements = std::mem::take(block).span_into_iter().peekable();
        let mut tail = block;
        let mut skips = false;
        while let Some((mut statement, span)) = statements.next() {
            let exits = match &mut statement {
                Statement::Continue => {
                    statement = Statement::Store { pointer: self.pointer, value: self.set };
                    true
                }
                Statement::Block(inner) => self.guard(inner),
                Statement::If { accept, reject, .. } => self.guard(accept) | self.guard(reject),
                Statement::Switch { cases, .. } => {
                    let mut exits = false;
                    for case in cases {
                        if self.guard(&mut case.body) {
                            exits = true;
                            if case.fall_through {
                                let condition = self.load(&mut case.body);
                                case.body.push(
                                    Statement::If {
                                        condition,
                                        accept: Block::from_vec(vec![Statement::Break]),
                                        reject: Block::new(),
                                    },
                                    span,
                                );
                            }
                        }
                    }
                    exits
                }
                _ => false,
            };
            tail.push(statement, span);
            skips |= exits;
            if exits && statements.peek().is_some() {
                let condition = self.load(tail);
                tail.push(
                    Statement::If { condition, accept: Block::new(), reject: Block::new() },
                    span,
                );
                let Some(Statement::If { reject, .. }) = tail.last_mut() else {
                    unreachable!()
                };
                tail = reject;
            }
        }
        skips
    }
}
