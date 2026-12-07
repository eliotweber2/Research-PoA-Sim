from dataclasses import dataclass
import cvxpy as cp
import numpy as np
import pyvis
from pyvis.network import Network

from typing import List, Dict

alpha = 0.2
beta = 10

edge_ind = 0 

edge_ind = 0 

digits = 5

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

def create_bpr_edge(distance: float, speed_limit: int, capacity: float, source: int, term: int):
    opt_func = lambda f: (distance/speed_limit) * f  + (distance*alpha * cp.power(f,beta+1)) / (speed_limit*math.pow(capacity, beta))
    nash_func = lambda f: (distance/speed_limit) * f  + (distance*alpha * cp.power(f,beta+1)) / (speed_limit*math.pow(capacity, beta)*(beta+1))
    cost_func = lambda f: f * (distance/speed_limit) * (1 + alpha*math.pow((f/capacity), beta))
    new_edge = Edge(edge_ind, opt_func, nash_func, cost_func, source, term)
    edge_ind += 1
    return new_edge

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

    return Flow(g, prob.value, dict([(k, round(f.value[k], digits)) for k in range(f.shape[0])]))

def get_nash_flow(g: Graph) -> Flow:
    f = cp.Variable(len(g.edges), nonneg=True)
    
    obj = cp.Minimize(cp.sum(
        [(g.edges[k].nash_func(f[k]) - g.edges[k].nash_func(0)) for k in range(f.shape[0])]
    ))

    constraints = create_flow_constraints(f,g)

    prob = cp.Problem(obj, constraints)
    prob.solve()

    
    cost = round(sum([g.edges[k].cost_func(f.value[k]) for k in range(f.shape[0])]), digits)

    return Flow(g, cost, dict([(k, round(f.value[k], digits)) for k in range(f.shape[0])]))

def visualize(flow: Flow) -> None:
    max_weight = max(list(flow.edge_flows.values()))
    net = Network()
    for node in flow.graph.nodes:
        net.add_node(node.id, label=str(node.id), shape="circle")

    for edge in flow.graph.edges:
        net.add_edge(edge.source, edge.term, weight=flow.edge_flows[edge.id]/max_weight)

    net.save_graph("opt.html")

graph = make_graph_braess()

opt = get_opt_flow(graph)
nash = get_nash_flow(graph)
 
print("Nash cost: ", nash.cost)
print("Optimal cost: ", opt.cost)
print("Price of anarchy: ", nash.cost/opt.cost)

visualize(opt)
