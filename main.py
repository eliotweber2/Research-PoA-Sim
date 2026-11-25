from dataclasses import dataclass
import cvxpy as cp
import numpy as np

from typing import List, Dict

alpha = 0.2
beta = 10

verbose = False

@dataclass
class Node:
    id: int
    is_source: bool = False
    source: int | None = None
    is_term: bool = False
    term: int | None = None

@dataclass
class Edge:
    id: int
    opt_func: function
    nash_func: function
    cost_func: function
    source: int
    term: int

@dataclass
class Graph:
    nodes: List[Node]
    node_ct: int
    edges: List[Edge]
    edge_ct: int
    r: Dict[int, int]

@dataclass
class Flow:
    graph: Graph
    cost: float
    edge_flows: Dict[int, int]

#Placeholder
def get_opt_func(a:int, b:int) -> function:
    return lambda f: a*cp.square(f)+f*b

def get_nash_func(a: int, b: int) -> function:
    return lambda f: 0.5*a*cp.square(f)+f*b

def get_cost_func(a: int, b:int) -> function:
    return lambda f: f * (a * f + b)

def make_graph_ex1() -> Graph:
    nodes = [Node(0, is_source=True, source=0), Node(1, is_term=True, term=0)]
    edges = [
        Edge(0, get_opt_func(1,0), get_nash_func(1,0), get_cost_func(1,0), 0, 1),
        Edge(1, get_opt_func(0,15), get_nash_func(0,15), get_cost_func(0, 15), 0, 1)
        ]
    edges.sort(key=lambda e: e.id)
    return Graph(nodes, len(nodes), edges, len(edges), {0:10})

def make_graph_braess() -> Graph:
    nodes = [
        Node(0, is_source=True, source=0),
        Node(1),
        Node(2),
        Node(3, is_term=True, term=0)
        ]

    edges = [
        Edge(0, get_opt_func(0,1), get_nash_func(0,1), get_cost_func(0,1),0,1),
        Edge(1, get_opt_func(1,0), get_nash_func(1,0), get_cost_func(1,0),0,2),
        Edge(2, get_opt_func(0,1), get_nash_func(0,1), get_cost_func(0,1),2,3),
        Edge(3, get_opt_func(1,0), get_nash_func(1,0), get_cost_func(1,0),1,3),
        Edge(4, get_opt_func(0,0), get_nash_func(0,0), get_cost_func(0,0),2,1)
    ]

    edges.sort(key=lambda edge: edge.id)

    return Graph(nodes, len(nodes), edges, len(edges), {0:1})

def get_cost(f: Flow) -> int: 
    cost = 0
    for edge in range(f.graph.edge_ct):
        edge_flow = f.edge_flows[edge]
        cost += edge_flow * f.graph.edges[edge].cost_func(edge_flow)
    
    return cost

def create_flow_constraints(f: cp.Variable, g: Graph) -> list:
    constraints = []
    for node in g.nodes:
        if not (node.is_source or node.is_term):
            entering_edges = [edge.id for edge in g.edges if edge.term == node.id]
            leaving_edges = [edge.id for edge in g.edges if edge.source == node.id]
            constraints.append(
                cp.sum([f[k] for k in range(f.shape[0]) if k in entering_edges]) == cp.sum([f[k] for k in range(f.shape[0]) if k in leaving_edges])
            )

    sources = [node for node in g.nodes if node.is_source]
    for source in sources:
        r = g.r[source.source]
        leaving_edges = [edge.id for edge in g.edges if edge.source == source.id]
        constraints.append(
            cp.sum([f[k] for k in range(f.shape[0]) if k in leaving_edges]) == r
        )

    terms = [node for node in g.nodes if node.is_term]
    for term in terms:
        r = g.r[term.term]
        entering_edges = [edge.id for edge in g.edges if edge.term == term.id]
        constraints.append(
            cp.sum([f[k] for k in range(f.shape[0]) if k in entering_edges]) == r
        )

    return constraints

def get_opt_flow(g: Graph) -> Flow:
    f = cp.Variable(len(g.edges), nonneg=True)

    obj = cp.Minimize(cp.sum(
        [g.edges[k].opt_func(f[k]) for k in range(f.shape[0])]
    ))

    constraints = create_flow_constraints(f,g)

    prob = cp.Problem(obj, constraints)
    prob.solve()
    if verbose:
        print("status:", prob.status)
        print("optimal value", prob.value)
        print("optimal flow", f.value)

    return Flow(g, prob.value, dict([(k, f.value[k]) for k in range(f.shape[0])]))

def get_nash_flow(g: Graph) -> Flow:
    f = cp.Variable(len(g.edges), nonneg=True)
    
    obj = cp.Minimize(cp.sum(
        [(g.edges[k].nash_func(f[k]) - g.edges[k].nash_func(0)) for k in range(f.shape[0])]
    ))

    constraints = create_flow_constraints(f,g)

    prob = cp.Problem(obj, constraints)
    prob.solve()

    
    cost = sum([g.edges[k].cost_func(f.value[k]) for k in range(f.shape[0])])

    if verbose: 
        print("status:", prob.status)
        print("optimal value", cost)
        print("optimal flow", f.value)

    return Flow(g, cost, dict([(k, f.value[k]) for k in range(f.shape[0])]))

graph = make_graph_braess()

opt = get_opt_flow(graph)
nash = get_nash_flow(graph)
 
print("Nash cost: ", nash.cost)
print("Optimal cost: ", opt.cost)
print("Price of anarchy: ", nash.cost/opt.cost)
